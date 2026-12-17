import asyncio
import io
import json
import logging
import os
import random
import re

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from docx import Document
from google import genai
from google.genai import types
from pypdf import PdfReader

logging.basicConfig(level=logging.INFO)

BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-2.5-flash"

user_sessions: dict[int, dict] = {}


def extract_questions_from_text(raw_text: str) -> list[str]:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    cleaned = []
    for ln in lines:
        item = re.sub(r"^(\d+[\).\-\:]|savol\s*\d+[\).\-\:]?)\s*", "", ln, flags=re.I).strip()
        if len(item) >= 5:
            cleaned.append(item)
    return cleaned if cleaned else ([raw_text.strip()] if raw_text.strip() else [])


def read_docx_bytes(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_txt:
                parts.append(row_txt)
    return "\n".join(parts)


def read_pdf_bytes(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n".join(p for p in pages if p)


async def extract_questions_with_gemini_image(img_bytes: bytes, mime_type: str) -> list[str]:
    prompt = (
        "Rasmdagi barcha imtihon/nazorat savollarini tartibli ro‘yxatga ajrat. "
        "Faqat JSON array ko‘rinishida javob qaytar, masalan: [\"1-savol\", \"2-savol\"]. "
        "Boshqa ortiqcha matn yozma."
    )
    resp = await asyncio.to_thread(
        client.models.generate_content,
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
            prompt,
        ],
    )
    txt = (resp.text or "").strip()
    txt = re.sub(r"^```json\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        arr = json.loads(txt)
        if isinstance(arr, list):
            return [str(x).strip() for x in arr if str(x).strip()]
    except Exception:
        pass
    return extract_questions_from_text(txt)


async def evaluate_audio_answer(question: str, audio_bytes: bytes, mime_type: str) -> str:
    system_instruction = (
        "Sen oliy o‘quv yurti yakuniy nazorat tekshiruvchisisan. "
        "Talabaning berilgan savolga aytgan og‘zaki (audio) javobini tahlil qil. "
        "Javobni qisqa, aniq va foydali qilib quyidagi 4 qismda yoz:\n"
        "1. Baholash: To‘g‘ri / Qisman to‘g‘ri / Noto‘g‘ri (aniqlik foizi)\n"
        "2. To‘g‘ri fikrlar: Talaba to‘g‘ri aytgan jihatlar\n"
        "3. Kamchiliklar: Xato, noaniqlik yoki tushirib qoldirilgan jihatlar\n"
        "4. Tavsiya: Keyingi safar nimalarga e’tibor berish va javobni qanday boyitish kerakligi"
    )
    resp = await asyncio.to_thread(
        client.models.generate_content,
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            f"Savol: {question}\nAudio javobni yuqoridagi mezonlar asosida bahola.",
        ],
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.3,
        ),
    )
    return (resp.text or "Javobni tahlil qilib bo‘lmadi.").strip()


def start_new_ticket(user_id: int) -> str | None:
    session = user_sessions.get(user_id)
    if not session or not session["questions"]:
        return None
    pool = session["questions"]
    count = min(5, len(pool))
    ticket = random.sample(pool, count)
    session["ticket"] = ticket
    session["idx"] = 0
    session["feedbacks"] = []

    ticket_lines = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(ticket))
    return (
        f"Sizga *{count} ta savoldan* iborat bilet tayyorlandi:\n\n"
        f"{ticket_lines}\n\n"
        f"👉 *1-savolga* og‘zaki javob yuboring (Telegram audio xabar / voice ko‘rinishida):\n"
        f"*{ticket[0]}*"
    )


@dp.message(CommandStart())
async def cmd_start(message: Message):
    await message.answer(
        "Assalomu alaykum! Yakuniy nazorat tayyorlov botiga xush kelibsiz.\n\n"
        "1. Savollaringizni *matn* ko‘rinishida yuboring yoki *.docx*, *.pdf* fayl / *rasm* tashlang.\n"
        "2. Bot savollarni olib, sizga *5 talik bilet* tuzadi.\n"
        "3. *1-savol* (va keyin qolgan savollar) javobini *audio xabar* qilib yuboring — SI uni tekshirib, "
        "kamchiliklari va tavsiyalari bilan javob beradi."
    )


@dp.message(F.document)
async def handle_document(message: Message):
    doc = message.document
    file_name = (doc.file_name or "").lower()
    buf = io.BytesIO()
    await bot.download(doc, destination=buf)
    data = buf.getvalue()

    if file_name.endswith(".docx"):
        text = read_docx_bytes(data)
    elif file_name.endswith(".pdf"):
        text = read_pdf_bytes(data)
    elif file_name.endswith(".txt"):
        text = data.decode("utf-8", errors="ignore")
    else:
        await message.answer("Iltimos, `.docx`, `.pdf` yoki `.txt` fayl yuboring.")
        return

    questions = extract_questions_from_text(text)
    if not questions:
        await message.answer("Fayldan savollar ajratib bo‘lmadi. Savollar aniq ko‘rinadigan fayl yuboring.")
        return

    user_sessions[message.from_user.id] = {
        "questions": questions,
        "ticket": [],
        "idx": 0,
        "feedbacks": [],
    }
    msg = start_new_ticket(message.from_user.id)
    await message.answer(f"Bazaga *{len(questions)} ta* savol qabul qilindi.\n\n{msg}", parse_mode="Markdown")


@dp.message(F.photo)
async def handle_photo(message: Message):
    wait_msg = await message.answer("Rasm o‘qilmoqda, biroz kuting...")
    photo = message.photo[-1]
    buf = io.BytesIO()
    await bot.download(photo, destination=buf)
    questions = await extract_questions_with_gemini_image(buf.getvalue(), "image/jpeg")

    if not questions:
        await wait_msg.edit_text("Rasmdan savollar aniqlanmadi. Matn aniqroq rasm yuboring.")
        return

    user_sessions[message.from_user.id] = {
        "questions": questions,
        "ticket": [],
        "idx": 0,
        "feedbacks": [],
    }
    msg = start_new_ticket(message.from_user.id)
    await wait_msg.delete()
    await message.answer(f"Rasmdan *{len(questions)} ta* savol ajratildi.\n\n{msg}", parse_mode="Markdown")


@dp.message(F.voice | F.audio)
async def handle_voice(message: Message):
    uid = message.from_user.id
    session = user_sessions.get(uid)
    if not session or not session["ticket"]:
        await message.answer("Avval savollar (matn, Word, PDF yoki rasm) yuboring, shunda bilet tayyorlayman.")
        return

    idx = session["idx"]
    ticket = session["ticket"]
    if idx >= len(ticket):
        await message.answer("Ushbu bilet savollari yakunlangan. Yangi bilet uchun yangi savollar yuboring.")
        return

    current_q = ticket[idx]
    wait_msg = await message.answer(f"*{idx + 1}-savol* audio javobi tahlil qilinmoqda...", parse_mode="Markdown")

    media = message.voice or message.audio
    mime_type = media.mime_type or ("audio/ogg" if message.voice else "audio/mpeg")
    buf = io.BytesIO()
    await bot.download(media, destination=buf)

    review = await evaluate_audio_answer(current_q, buf.getvalue(), mime_type)
    session["feedbacks"].append((idx + 1, current_q, review))
    session["idx"] += 1

    await wait_msg.delete()
    await message.answer(
        f"📌 *{idx + 1}-savol tahlili:*\n\n{review}",
        parse_mode="Markdown",
    )

    next_idx = session["idx"]
    if next_idx < len(ticket):
        await message.answer(
            f"Endi *{next_idx + 1}-savolga* audio javob yuboring:\n*{ticket[next_idx]}*",
            parse_mode="Markdown",
        )
    else:
        await message.answer(
            "✅ *Bilet bo‘yicha barcha savollar tekshirildi!*\n"
            "Yana mashq qilish uchun yangi savollar (matn, Word, PDF yoki rasm) yuborishingiz mumkin.",
            parse_mode="Markdown",
        )


@dp.message(F.text & ~F.text.startswith("/"))
async def handle_text_questions(message: Message):
    questions = extract_questions_from_text(message.text)
    if not questions:
        await message.answer("Savollar matni bo‘sh ko‘rinadi.")
        return

    user_sessions[message.from_user.id] = {
        "questions": questions,
        "ticket": [],
        "idx": 0,
        "feedbacks": [],
    }
    msg = start_new_ticket(message.from_user.id)
    await message.answer(f"*{len(questions)} ta* savol qabul qilindi.\n\n{msg}", parse_mode="Markdown")


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
