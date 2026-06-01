from surveillance_core import STATE

PROJECT_KB = {
    "yolo": (
        "YOLO — real-time object detection modeli. Bu projectda YOLO har bir video frame ichidan "
        "car, motorcycle, bus va truck obyektlarini topadi, bounding box chizadi va ID bilan tracking qiladi."
    ),
    "opencv": (
        "OpenCV video oqimini o'qish, frame resize qilish, bounding box, trajectory, text overlay va "
        "MJPEG live stream yaratish uchun ishlatiladi."
    ),
    "bi": (
        "Business Intelligence qismi KPI cards, FPS, detected vehicles count, active tracks, event table, "
        "CSV report va dashboard orqali ko'rsatiladi."
    ),
    "pipeline": (
        "Pipeline: video source → OpenCV frame capture → YOLO detection/tracking → unique boxed vehicle counting → "
        "event dataframe/CSV → FastAPI dashboard → AI chat assistant."
    ),
    "counting": (
        "Hozirgi final versiyada sanash line crossing bilan emas. YOLO qaysi transportni boxga olsa, "
        "shu track_id bir marta sanaladi. Shuning uchun yurmay turgan transportlar ham aniqlansa countga qo'shiladi."
    ),
    "line": (
        "Virtual line hozir mantiqan video o'rtasida turadi, lekin ko'rinmaydi va sanashga ta'sir qilmaydi. "
        "Agar kerak bo'lsa config.py ichida SHOW_VIRTUAL_LINE=True qilib ko'rsatish mumkin."
    ),
    "privacy": (
        "Privacy/security uchun yuzni identifikatsiya qilmaslik, shaxsiy ma'lumot saqlamaslik, kamera manbasini himoyalash, "
        "CSV reportda faqat texnik eventlarni saqlash va foydalanuvchiga monitoring haqida ogohlantirish tavsiya qilinadi."
    ),
    "report": (
        "Report reports/vehicle_events.csv fayliga yoziladi. Unda event_id, track_id, object_type, confidence, "
        "frame_number, time_seconds, event va date_time saqlanadi."
    ),
    "accuracy": (
        "Aniqlik confidence limit, video sifati, yorug'lik, kamera burchagi va YOLO modeliga bog'liq. "
        "Aniqlikni oshirish uchun YOLOv8s ishlatish mumkin, lekin u sekinroq."
    ),
    "performance": (
        "Qotishni kamaytirish uchun OUTPUT_WIDTH va YOLO_IMAGE_SIZE pasaytiriladi, FRAME_SKIP oshiriladi. "
        "Eng tez variant: yolov8n.pt, 760 width, imgsz 320, frame skip 3."
    ),
    "assignment": (
        "Bu project Unit 12 Business Intelligence uchun mos: AI monitoring, YOLO, OpenCV, real-time dashboard, "
        "data pipeline, KPI, CSV reporting, analytics, privacy/security va system evaluation qismlarini ko'rsatadi."
    ),
}


def answer_question(question: str) -> str:
    q = (question or "").lower().strip()
    s = STATE.snapshot()

    if not q:
        return "Savol yozing. Masalan: nechta transport aniqlandi, FPS qancha, pipeline qanday, report qayerda?"

    if any(x in q for x in ["nechta", "count", "sanadi", "aniqlandi", "detected", "mashina", "transport"]):
        return (
            f"Hozirgacha YOLO boxga olgan unique transportlar soni: {s['total_count']} ta. "
            f"Active tracks: {s['active_tracks']}. Jami eventlar: {s['events']}. "
            "Bu final versiyada yurmay turgan transportlar ham boxga olinsa sanaladi."
        )
    if any(x in q for x in ["fps", "tez", "qot", "sekin", "performance", "optimize"]):
        return f"Hozirgi FPS: {s['fps']}. {PROJECT_KB['performance']}"
    if any(x in q for x in ["status", "ishlay", "run", "source"]):
        return f"Status: {'ishlayapti' if s['running'] else 'to‘xtagan'}. Source: {s['source']}. Frame: {s['frame_number']}. Last error: {s['last_error'] or 'yo‘q'}."
    if any(x in q for x in ["csv", "report", "hisobot", "dataframe", "jadval"]):
        return PROJECT_KB["report"]
    if any(x in q for x in ["line", "chiziq", "virtual"]):
        return PROJECT_KB["line"]
    if any(x in q for x in ["sanash", "counting", "yurmay", "turgan", "stationary", "park"]):
        return PROJECT_KB["counting"]
    if "yolo" in q:
        return PROJECT_KB["yolo"]
    if "opencv" in q:
        return PROJECT_KB["opencv"]
    if any(x in q for x in ["pipeline", "arxitektura", "architecture"]):
        return PROJECT_KB["pipeline"]
    if any(x in q for x in ["privacy", "security", "xavfsiz", "maxfiy", "ethic", "etika"]):
        return PROJECT_KB["privacy"]
    if any(x in q for x in ["bi", "dashboard", "kpi", "business intelligence"]):
        return PROJECT_KB["bi"]
    if any(x in q for x in ["accuracy", "aniqlik", "xato", "model"]):
        return PROJECT_KB["accuracy"]
    if any(x in q for x in ["assignment", "unit 12", "vazifa", "loyiha"]):
        return PROJECT_KB["assignment"]

    return (
        "Men AI Surveillance BI assistantiman. Hozirgi real statistikani ham bilaman: "
        f"detected vehicles={s['total_count']}, FPS={s['fps']}, active tracks={s['active_tracks']}. "
        "Siz YOLO, OpenCV, pipeline, report, privacy/security, performance yoki sanash logikasi haqida so'rashingiz mumkin."
    )
