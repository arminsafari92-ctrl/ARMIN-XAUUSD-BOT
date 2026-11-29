import os
import io
import logging
from datetime import timezone

import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import (
    Application, CommandHandler, MessageHandler, ContextTypes, filters
)

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO
)
log = logging.getLogger("armin-gold")

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TD_KEY = os.getenv("TWELVE_DATA_API_KEY", "").strip()
SYMBOL = os.getenv("GOLD_SYMBOL", "XAU/USD")
INTERVAL = "5min"
OUTPUTSIZE = 300

if not BOT_TOKEN:
    raise RuntimeError("Missing TELEGRAM_BOT_TOKEN environment variable")
if not TD_KEY:
    raise RuntimeError("Missing TWELVE_DATA_API_KEY environment variable")


def get_candles():
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "outputsize": OUTPUTSIZE,
        "apikey": TD_KEY,
        "format": "JSON",
        "timezone": "UTC",
    }
    response = requests.get(url, params=params, timeout=25)
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        message = payload.get("message") or payload.get("code") or str(payload)
        raise RuntimeError(f"Market data API error: {message}")

    df = pd.DataFrame(payload["values"])
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    else:
        df["volume"] = np.nan

    df["datetime"] = pd.to_datetime(
        df["datetime"], utc=True, errors="coerce"
    )
    df = df.dropna(
        subset=["datetime", "open", "high", "low", "close"]
    )
    df = df.sort_values("datetime").reset_index(drop=True)

    if len(df) < 80:
        raise RuntimeError(
            "Not enough 5-minute candles returned by the data provider."
        )
    return df


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(
        alpha=1 / period, adjust=False
    ).mean()
    loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / period, adjust=False
    ).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def analyze(df):
    d = df.copy()

    # Moving averages and momentum indicators
    d["ema20"] = d.close.ewm(span=20, adjust=False).mean()
    d["ema50"] = d.close.ewm(span=50, adjust=False).mean()
    d["ema200"] = d.close.ewm(span=200, adjust=False).mean()
    d["rsi"] = rsi(d.close)

    fast = d.close.ewm(span=12, adjust=False).mean()
    slow = d.close.ewm(span=26, adjust=False).mean()
    d["macd"] = fast - slow
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d.macd - d.macd_signal

    prev_close = d.close.shift(1)
    tr = pd.concat([
        d.high - d.low,
        (d.high - prev_close).abs(),
        (d.low - prev_close).abs()
    ], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # Confirmed swing points: a point is confirmed only after
    # `swing_window` candles have formed on its right side.
    swing_window = 3
    width = 2 * swing_window + 1
    rolling_low = d.low.rolling(width, center=True).min()
    rolling_high = d.high.rolling(width, center=True).max()
    d["swing_low"] = d.low.where(d.low.eq(rolling_low))
    d["swing_high"] = d.high.where(d.high.eq(rolling_high))

    # Label swing structure as HH / HL / LH / LL.
    d["swing_low_label"] = ""
    d["swing_high_label"] = ""
    previous_low = None
    previous_high = None

    for idx in d.index:
        low_value = d.at[idx, "swing_low"]
        high_value = d.at[idx, "swing_high"]

        if pd.notna(low_value):
            if previous_low is not None:
                d.at[idx, "swing_low_label"] = (
                    "HL" if low_value > previous_low else "LL"
                )
            else:
                d.at[idx, "swing_low_label"] = "L"
            previous_low = float(low_value)

        if pd.notna(high_value):
            if previous_high is not None:
                d.at[idx, "swing_high_label"] = (
                    "HH" if high_value > previous_high else "LH"
                )
            else:
                d.at[idx, "swing_high_label"] = "H"
            previous_high = float(high_value)

    last = d.iloc[-1]
    recent = d.iloc[-150:]
    price = float(last.close)

    supports = recent.loc[
        recent.swing_low.notna(), "swing_low"
    ].tail(8).tolist()
    resistances = recent.loc[
        recent.swing_high.notna(), "swing_high"
    ].tail(8).tolist()

    below = [float(x) for x in supports if x < price]
    above = [float(x) for x in resistances if x > price]
    support = max(below) if below else float(recent.low.min())
    resistance = min(above) if above else float(recent.high.max())

    # Keep the original signal scoring rules intact.
    score = 0
    reasons = []

    if last.ema20 > last.ema50:
        score += 1
        reasons.append("EMA20 بالاتر از EMA50 است")
    else:
        score -= 1
        reasons.append("EMA20 پایین‌تر از EMA50 است")

    if last.close > last.ema20:
        score += 1
        reasons.append("قیمت بالای EMA20 قرار دارد")
    else:
        score -= 1
        reasons.append("قیمت زیر EMA20 قرار دارد")

    if last.macd_hist > 0:
        score += 1
        reasons.append("هیستوگرام MACD مثبت است")
    else:
        score -= 1
        reasons.append("هیستوگرام MACD منفی است")

    if 50 < last.rsi < 70:
        score += 1
        reasons.append(f"RSI برابر {last.rsi:.1f} و متمایل به صعود است")
    elif 30 < last.rsi < 50:
        score -= 1
        reasons.append(f"RSI برابر {last.rsi:.1f} و متمایل به نزول است")
    elif last.rsi >= 70:
        reasons.append(f"RSI برابر {last.rsi:.1f}؛ احتمال اشباع خرید")
    elif last.rsi <= 30:
        reasons.append(f"RSI برابر {last.rsi:.1f}؛ احتمال اشباع فروش")

    p, c = d.iloc[-2], d.iloc[-1]
    bullish_engulf = (
        c.close > c.open and p.close < p.open
        and c.open <= p.close and c.close >= p.open
    )
    bearish_engulf = (
        c.close < c.open and p.close > p.open
        and c.open >= p.close and c.close <= p.open
    )
    if bullish_engulf:
        score += 1
        reasons.append("الگوی کندل پوشای صعودی دیده شد")
    if bearish_engulf:
        score -= 1
        reasons.append("الگوی کندل پوشای نزولی دیده شد")

    atr = float(last.atr) if pd.notna(last.atr) else price * 0.001
    if score >= 3:
        signal = "BUY"
        entry = price
        sl = entry - 1.5 * atr
        risk = entry - sl
        targets = [entry + risk, entry + 2 * risk, entry + 3 * risk]
    elif score <= -3:
        signal = "SELL"
        entry = price
        sl = entry + 1.5 * atr
        risk = sl - entry
        targets = [entry - risk, entry - 2 * risk, entry - 3 * risk]
    else:
        signal = "NO TRADE"
        entry = sl = None
        targets = []

    trend = "صعودی" if last.ema20 > last.ema50 else "نزولی"

    return {
        "df": d,
        "price": price,
        "support": support,
        "resistance": resistance,
        "signal": signal,
        "entry": entry,
        "sl": sl,
        "targets": targets,
        "score": score,
        "rsi": float(last.rsi) if pd.notna(last.rsi) else 50.0,
        "trend": trend,
        "reasons": reasons,
        "candle_time": last.datetime
    }


def make_chart(result):
    # Four-panel dark chart: price, volume, MACD and RSI.
    d = result["df"].tail(100).copy().reset_index(drop=True)
    x = mdates.date2num(d.datetime.dt.to_pydatetime())

    if len(x) > 1:
        candle_width = (x[1] - x[0]) * 0.68
    else:
        candle_width = 0.003

    bg = "#0b1110"
    panel = "#101a16"
    grid = "#2a3831"
    text = "#d6e0da"
    green = "#18c77a"
    red = "#f04452"

    fig = plt.figure(figsize=(16, 11), facecolor=bg)
    gs = fig.add_gridspec(
        4, 1, height_ratios=[6.2, 1.25, 1.8, 1.8],
        hspace=0.08
    )
    ax = fig.add_subplot(gs[0])
    ax_vol = fig.add_subplot(gs[1], sharex=ax)
    ax_macd = fig.add_subplot(gs[2], sharex=ax)
    ax_rsi = fig.add_subplot(gs[3], sharex=ax)

    for axis in (ax, ax_vol, ax_macd, ax_rsi):
        axis.set_facecolor(panel)
        axis.grid(True, color=grid, alpha=0.55, linewidth=0.6)
        axis.tick_params(colors=text, labelsize=8)
        for spine in axis.spines.values():
            spine.set_color("#34443b")

    # Candlesticks
    for xi, (_, row) in zip(x, d.iterrows()):
        up = row.close >= row.open
        color = green if up else red
        ax.vlines(
            xi, row.low, row.high, color=color,
            linewidth=1.05, zorder=2
        )
        bottom = min(row.open, row.close)
        body_height = max(
            abs(row.close - row.open),
            result["price"] * 0.000012
        )
        ax.add_patch(Rectangle(
            (xi - candle_width / 2, bottom),
            candle_width, body_height,
            facecolor=color, edgecolor=color,
            linewidth=0.5, zorder=3
        ))

    # EMA lines
    ax.plot(x, d.ema20, color="#f4c95d", linewidth=1.35, label="EMA 20")
    ax.plot(x, d.ema50, color="#55a7ff", linewidth=1.35, label="EMA 50")
    ax.plot(x, d.ema200, color="#c084fc", linewidth=1.45, label="EMA 200")

    # Support and resistance bands
    support = float(result["support"])
    resistance = float(result["resistance"])
    zone_half = max(result["price"] * 0.00025, 0.05)
    ax.axhspan(
        support - zone_half, support + zone_half,
        color=green, alpha=0.12, label="Support zone"
    )
    ax.axhspan(
        resistance - zone_half, resistance + zone_half,
        color=red, alpha=0.12, label="Resistance zone"
    )
    ax.axhline(support, color=green, linestyle="--", linewidth=1.0)
    ax.axhline(resistance, color=red, linestyle="--", linewidth=1.0)

    # Mark confirmed swing highs/lows with structural labels.
    highs = d[d.swing_high.notna()]
    lows = d[d.swing_low.notna()]

    for _, row in highs.iterrows():
        label = row.swing_high_label
        ax.scatter(
            mdates.date2num(row.datetime.to_pydatetime()),
            row.swing_high, marker="v", s=42,
            color=red, edgecolors="white", linewidths=0.35,
            zorder=5
        )
        if label:
            ax.annotate(
                label,
                (mdates.date2num(row.datetime.to_pydatetime()), row.swing_high),
                xytext=(0, 9), textcoords="offset points",
                ha="center", color="#ff8790", fontsize=8,
                fontweight="bold"
            )

    for _, row in lows.iterrows():
        label = row.swing_low_label
        ax.scatter(
            mdates.date2num(row.datetime.to_pydatetime()),
            row.swing_low, marker="^", s=42,
            color=green, edgecolors="white", linewidths=0.35,
            zorder=5
        )
        if label:
            ax.annotate(
                label,
                (mdates.date2num(row.datetime.to_pydatetime()), row.swing_low),
                xytext=(0, -14), textcoords="offset points",
                ha="center", color="#63e6a8", fontsize=8,
                fontweight="bold"
            )

    # Signal levels
    if result["signal"] != "NO TRADE":
        ax.axhline(
            result["entry"], color="white", linestyle=":",
            linewidth=1.0, label="Entry"
        )
        ax.axhline(
            result["sl"], color="#ff6b6b", linestyle=":",
            linewidth=1.0, label="Stop Loss"
        )
        for i, target in enumerate(result["targets"], 1):
            ax.axhline(
                target, color="#20d889", linestyle=":",
                alpha=0.85, linewidth=0.9, label=f"TP{i}"
            )

    ax.set_title(
        f"ARMIN GOLD AI  |  {SYMBOL}  |  M5  |  {result['signal']}",
        color="white", fontsize=15, fontweight="bold", pad=12
    )
    ax.set_ylabel("Price (USD)", color=text, fontsize=9)
    ax.legend(
        loc="upper left", facecolor="#17231d",
        edgecolor="#34443b", labelcolor="white",
        fontsize=8, ncol=4
    )
    ax.margins(x=0.015)

    # Volume panel (Twelve Data may not provide volume for spot gold).
    volume = d["volume"].fillna(0)
    vol_colors = [
        green if row.close >= row.open else red
        for _, row in d.iterrows()
    ]
    ax_vol.bar(
        x, volume, width=candle_width,
        color=vol_colors, alpha=0.75
    )
    ax_vol.set_ylabel("Volume", color=text, fontsize=8)
    if volume.max() <= 0:
        ax_vol.text(
            0.5, 0.5, "Volume not supplied by data provider",
            transform=ax_vol.transAxes, ha="center", va="center",
            color="#9aa9a0", fontsize=8
        )

    # MACD panel
    hist_colors = [
        green if value >= 0 else red
        for value in d.macd_hist.fillna(0)
    ]
    ax_macd.bar(
        x, d.macd_hist.fillna(0), width=candle_width,
        color=hist_colors, alpha=0.65
    )
    ax_macd.plot(x, d.macd, color="#55a7ff", linewidth=1.0, label="MACD")
    ax_macd.plot(
        x, d.macd_signal, color="#f4c95d",
        linewidth=1.0, label="Signal"
    )
    ax_macd.axhline(0, color="#829087", linewidth=0.7)
    ax_macd.set_ylabel("MACD", color=text, fontsize=8)
    ax_macd.legend(
        loc="upper left", facecolor="#17231d",
        edgecolor="#34443b", labelcolor="white", fontsize=7, ncol=2
    )

    # RSI panel
    ax_rsi.plot(x, d.rsi, color="#c084fc", linewidth=1.15, label="RSI 14")
    ax_rsi.axhline(70, color=red, linestyle="--", linewidth=0.8)
    ax_rsi.axhline(50, color="#829087", linestyle=":", linewidth=0.7)
    ax_rsi.axhline(30, color=green, linestyle="--", linewidth=0.8)
    ax_rsi.fill_between(x, 30, 70, color="#8b5cf6", alpha=0.06)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI", color=text, fontsize=8)
    ax_rsi.set_xlabel("Time (UTC)", color=text, fontsize=9)
    ax_rsi.legend(
        loc="upper left", facecolor="#17231d",
        edgecolor="#34443b", labelcolor="white", fontsize=7
    )

    ax_rsi.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M", tz=timezone.utc)
    )
    plt.setp(ax.get_xticklabels(), visible=False)
    plt.setp(ax_vol.get_xticklabels(), visible=False)
    plt.setp(ax_macd.get_xticklabels(), visible=False)
    fig.autofmt_xdate()
    fig.tight_layout(pad=1.5)

    output = io.BytesIO()
    fig.savefig(
        output, format="png", dpi=170,
        facecolor=fig.get_facecolor()
    )
    plt.close(fig)
    output.seek(0)
    output.name = "armin_gold_chart.png"
    return output


def format_report(r):
    d = r["df"]
    latest = d.iloc[-1]
    recent_highs = d[d.swing_high.notna()].tail(2)
    recent_lows = d[d.swing_low.notna()].tail(2)

    structure = []
    if len(recent_highs) >= 2:
        structure.append(
            f"سقف اخیر: {recent_highs.iloc[-1].swing_high_label}"
        )
    if len(recent_lows) >= 2:
        structure.append(
            f"کف اخیر: {recent_lows.iloc[-1].swing_low_label}"
        )

    lines = [
        "🟡 ARMIN GOLD AI | XAUUSD",
        "⏱ تایم‌فریم: ۵ دقیقه",
        f"💰 آخرین قیمت کندل دریافتی: {r['price']:.2f}",
        f"📈 روند کوتاه‌مدت: {r['trend']}",
        f"🟢 حمایت نزدیک: {r['support']:.2f}",
        f"🔴 مقاومت نزدیک: {r['resistance']:.2f}",
        f"📊 RSI(14): {r['rsi']:.1f}",
    ]
    if structure:
        lines.extend(["🔎 ساختار سقف و کف:", *structure])

    lines += [
        f"🕒 زمان آخرین کندل: {r['candle_time'].strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        f"🎯 نتیجه: {r['signal']} | امتیاز جهت‌دار: {r['score']}",
    ]

    if r["signal"] != "NO TRADE":
        lines += [
            f"ورود فرضی: {r['entry']:.2f}",
            f"حد ضرر: {r['sl']:.2f}",
            f"TP1: {r['targets'][0]:.2f}",
            f"TP2: {r['targets'][1]:.2f}",
            f"TP3: {r['targets'][2]:.2f}",
        ]

    lines += ["", "🧠 دلایل تحلیل:"]
    lines += [f"• {x}" for x in r["reasons"]]
    lines += [
        "",
        "⚠️ تحلیل تکنیکال خودکار است، نه توصیه مالی. قیمت و سیگنال را پیش از معامله در بروکر خود تأیید کن.",
        "ℹ️ منبع: Twelve Data؛ زمان و دقت قیمت تابع پلن API است."
    ]
    return "\n".join(lines)


MENU_KEYBOARD = ReplyKeyboardMarkup(
    [
        [KeyboardButton("📊 تحلیل کامل"), KeyboardButton("💰 قیمت زنده")],
        [KeyboardButton("📈 نمودار"), KeyboardButton("🔔 فعال‌سازی هشدار")],
        [KeyboardButton("🔕 خاموش‌کردن هشدار"), KeyboardButton("ℹ️ راهنما")],
    ],
    resize_keyboard=True,
    one_time_keyboard=False,
    is_persistent=True,
    input_field_placeholder="یک گزینه را انتخاب کن…",
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "سلام! به ARMIN GOLD AI خوش آمدی.\n"
        "از منوی پایین صفحه، هر زمان خواستی تحلیل یا قیمت را انتخاب کن.",
        reply_markup=MENU_KEYBOARD
    )

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await start(update, context)


async def get_analysis():
    candles = get_candles()
    return analyze(candles)


async def price_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        r = await get_analysis()
        await update.message.reply_text(
            f"XAUUSD | M5\nآخرین قیمت کندل: {r['price']:.2f}\n"
            f"روند: {r['trend']}\nحمایت: {r['support']:.2f}\n"
            f"مقاومت: {r['resistance']:.2f}\n"
            f"زمان کندل: {r['candle_time'].strftime('%H:%M UTC')}"
        )
    except Exception as e:
        log.exception("price error")
        await update.message.reply_text(f"خطا در دریافت قیمت: {e}")


async def analyze_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text(
        "در حال دریافت کندل‌ها و ساخت چارت حرفه‌ای M5…"
    )
    chart = None
    try:
        r = await get_analysis()
        chart = make_chart(r)
        await context.bot.send_photo(
            chat_id=update.effective_chat.id,
            photo=chart,
            caption=format_report(r)
        )
        await msg.delete()
    except Exception as e:
        log.exception("analysis error")
        await msg.edit_text(f"تحلیل انجام نشد: {e}")
    finally:
        if chart is not None:
            chart.close()


async def menu_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    choice = (update.message.text or "").strip()
    if choice in ("📊 تحلیل کامل", "📈 نمودار"):
        await analyze_cmd(update, context)
    elif choice == "💰 قیمت زنده":
        await price_cmd(update, context)
    elif choice == "🔔 فعال‌سازی هشدار":
        await alerts_on(update, context)
    elif choice == "🔕 خاموش‌کردن هشدار":
        await alerts_off(update, context)
    elif choice == "ℹ️ راهنما":
        await start(update, context)


async def alert_job(context: ContextTypes.DEFAULT_TYPE):
    chat_id = context.job.chat_id
    chart = None
    try:
        r = await get_analysis()
        key = f"{r['signal']}|{r['candle_time']}"
        previous = context.application.bot_data.get(f"last_alert_{chat_id}")
        if r["signal"] != "NO TRADE" and key != previous:
            chart = make_chart(r)
            await context.bot.send_photo(
                chat_id=chat_id, photo=chart, caption=format_report(r)
            )
            context.application.bot_data[f"last_alert_{chat_id}"] = key
    except Exception:
        log.exception("alert job error")
    finally:
        if chart is not None:
            chart.close()


async def alerts_on(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    name = f"alerts_{chat_id}"
    for job in context.job_queue.get_jobs_by_name(name):
        job.schedule_removal()

    context.job_queue.run_repeating(
        alert_job, interval=300, first=5,
        chat_id=chat_id, name=name
    )
    await update.message.reply_text(
        "هشدار خودکار فعال شد. هر ۵ دقیقه بازار بررسی می‌شود؛ "
        "فقط سیگنال‌های دارای تأیید ارسال می‌شوند."
    )


async def alerts_off(update: Update, context: ContextTypes.DEFAULT_TYPE):
    name = f"alerts_{update.effective_chat.id}"
    jobs = context.job_queue.get_jobs_by_name(name)
    for job in jobs:
        job.schedule_removal()
    await update.message.reply_text("هشدار خودکار خاموش شد.")


def main():
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("price", price_cmd))
    app.add_handler(CommandHandler("analyze", analyze_cmd))
    app.add_handler(CommandHandler("alerts_on", alerts_on))
    app.add_handler(CommandHandler("alerts_off", alerts_off))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, menu_handler))
    log.info("ARMIN XAUUSD BOT is starting")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
