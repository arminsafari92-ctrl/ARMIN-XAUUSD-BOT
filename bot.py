import os
import io
import logging
from datetime import datetime, timezone

import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from telegram import Update
from telegram.ext import (
    Application, CommandHandler, ContextTypes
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
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    df = df.sort_values("datetime").reset_index(drop=True)
    if len(df) < 80:
        raise RuntimeError("Not enough 5-minute candles returned by the data provider.")
    return df


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def analyze(df):
    d = df.copy()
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
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()

    # Local swing points. Levels are approximate zones, not guaranteed barriers.
    window = 3
    d["swing_low"] = d.low[(d.low == d.low.rolling(2*window+1, center=True).min())]
    d["swing_high"] = d.high[(d.high == d.high.rolling(2*window+1, center=True).max())]
    last = d.iloc[-1]
    recent = d.iloc[-150:]
    price = float(last.close)
    supports = recent.loc[recent.swing_low.notna(), "swing_low"].tail(8).tolist()
    resistances = recent.loc[recent.swing_high.notna(), "swing_high"].tail(8).tolist()

    below = [float(x) for x in supports if x < price]
    above = [float(x) for x in resistances if x > price]
    support = max(below) if below else float(recent.low.min())
    resistance = min(above) if above else float(recent.high.max())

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

    # Basic engulfing confirmation using the last two completed candles.
    p, c = d.iloc[-2], d.iloc[-1]
    bullish_engulf = (c.close > c.open and p.close < p.open and
                      c.open <= p.close and c.close >= p.open)
    bearish_engulf = (c.close < c.open and p.close > p.open and
                      c.open >= p.close and c.close <= p.open)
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
        targets = [entry + risk, entry + 2*risk, entry + 3*risk]
    elif score <= -3:
        signal = "SELL"
        entry = price
        sl = entry + 1.5 * atr
        risk = sl - entry
        targets = [entry - risk, entry - 2*risk, entry - 3*risk]
    else:
        signal = "NO TRADE"
        entry = sl = None
        targets = []

    trend = "صعودی" if last.ema20 > last.ema50 else "نزولی"
    return {
        "df": d, "price": price, "support": support,
        "resistance": resistance, "signal": signal,
        "entry": entry, "sl": sl, "targets": targets,
        "score": score, "rsi": float(last.rsi),
        "trend": trend, "reasons": reasons,
        "candle_time": last.datetime
    }


def make_chart(result):
    d = result["df"].tail(90).copy()
    fig, ax = plt.subplots(figsize=(13, 7), facecolor="#0b1110")
    ax.set_facecolor("#0b1110")
    x = mdates.date2num(d.datetime.dt.to_pydatetime())
    width = (x[1] - x[0]) * 0.68 if len(x) > 1 else 0.003
    for xi, (_, row) in zip(x, d.iterrows()):
        up = row.close >= row.open
        color = "#18c77a" if up else "#f04452"
        ax.vlines(xi, row.low, row.high, color=color, linewidth=1)
        bottom = min(row.open, row.close)
        height = max(abs(row.close-row.open), result["price"]*0.000015)
        rect = plt.Rectangle((xi-width/2, bottom), width, height,
                             facecolor=color, edgecolor=color, linewidth=0.6)
        ax.add_patch(rect)

    ax.plot(x, d.ema20, color="#f3c969", linewidth=1.2, label="EMA 20")
    ax.plot(x, d.ema50, color="#67a9ff", linewidth=1.2, label="EMA 50")
    ax.axhline(result["support"], color="#19c77a", linestyle="--",
               linewidth=1.2, label="Support")
    ax.axhline(result["resistance"], color="#f04452", linestyle="--",
               linewidth=1.2, label="Resistance")
    if result["signal"] != "NO TRADE":
        ax.axhline(result["entry"], color="white", linestyle=":", label="Entry")
        ax.axhline(result["sl"], color="#ff5b5b", linestyle=":", label="Stop Loss")
        for i, target in enumerate(result["targets"], 1):
            ax.axhline(target, color="#20d889", linestyle=":", alpha=.8,
                       label=f"TP{i}")
    ax.set_title(f"ARMIN GOLD AI | XAUUSD | M5 | {result['signal']}",
                 color="white", fontsize=15, pad=14)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=timezone.utc))
    ax.grid(alpha=.15, color="white")
    ax.tick_params(colors="#c9d3cf")
    for spine in ax.spines.values():
        spine.set_color("#35413c")
    ax.legend(facecolor="#17211c", labelcolor="white", fontsize=8, ncol=4)
    fig.autofmt_xdate()
    fig.tight_layout()
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    output.seek(0)
    return output


def format_report(r):
    lines = [
        "🟡 ARMIN GOLD AI | XAUUSD",
        "⏱ تایم‌فریم: ۵ دقیقه",
        f"💰 آخرین قیمت کندل دریافتی: {r['price']:.2f}",
        f"📈 روند کوتاه‌مدت: {r['trend']}",
        f"🟢 حمایت نزدیک: {r['support']:.2f}",
        f"🔴 مقاومت نزدیک: {r['resistance']:.2f}",
        f"📊 RSI(14): {r['rsi']:.1f}",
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


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "سلام! به ARMIN XAUUSD BOT خوش آمدی.\n\n"
        "/price - قیمت و وضعیت آخرین کندل\n"
        "/analyze - تحلیل کامل، چارت M5 و حمایت/مقاومت\n"
        "/alerts_on - هشدار خودکار هر ۵ دقیقه\n"
        "/alerts_off - خاموش کردن هشدارها\n"
        "/help - راهنما"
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
    msg = await update.message.reply_text("در حال دریافت کندل‌ها و تحلیل نمودار M5…")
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


async def alert_job(context: ContextTypes.DEFAULT_TYPE):
    chat_id = context.job.chat_id
    try:
        r = await get_analysis()
        key = f"{r['signal']}|{r['candle_time']}"
        previous = context.application.bot_data.get(f"last_alert_{chat_id}")
        if r["signal"] != "NO TRADE" and key != previous:
            context.application.bot_data[f"last_alert_{chat_id}"] = key
            chart = make_chart(r)
            await context.bot.send_photo(
                chat_id=chat_id, photo=chart, caption=format_report(r)
            )
    except Exception:
        log.exception("alert job error")


async def alerts_on(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    name = f"alerts_{chat_id}"
    for job in context.job_queue.get_jobs_by_name(name):
        job.schedule_removal()
    context.job_queue.run_repeating(
        alert_job, interval=300, first=5, chat_id=chat_id, name=name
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
    log.info("ARMIN XAUUSD BOT is starting")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
