"""Ekran metinleri (Kivy'den bağımsız, test edilebilir). Roboto'da olmayan simgeler yerine düz Türkçe etiket."""
from __future__ import annotations

TAG = {"ok": "TAMAM", "veto": "DURDU", "atla": "ATLANDI", "bilgi": "BİLGİ"}


def format_status(st: dict) -> str:
    h = st.get("hesap")
    acc = f"{'DEMO' if h.get('demo') else 'CANLI'} hesap {h.get('no')}, bakiye {h.get('bakiye', 0):,.2f}$" if h else "MT5 bağlı değil"
    mod = ", ".join(f"{s}: {'model var' if v else 'MODEL YOK'}" for s, v in (st.get("sampiyon") or {}).items())
    extra = []
    if not st.get("saat_farki_onayli"):
        extra.append("UYARI: broker saat farkı sunucuda onaylanmadı")
    if st.get("haber_takvimi_var") is False:
        extra.append("UYARI: haber takvimi yok (öneri üretilmez)")
    guide = st.get("rehber") or []
    return "\n".join([acc, mod] + extra + ([""] + ["▶ " + g for g in guide] if guide else []))


def format_tasks(tasks: list) -> str:
    return "\n".join(f"[{TAG.get(t.get('durum'), t.get('durum'))}] {t.get('ad')}: {t.get('ayrinti')}" for t in tasks or [])


def format_scan(r: dict) -> str:
    head = (r.get("ozet") or "ÖNERİ YOK: " + (r.get("neden") or "-")) if r.get("onay") else "ÖNERİ YOK: " + (r.get("neden") or "-")
    notes = r.get("piyasa_ozeti") or []
    guide = r.get("rehber") or []
    return (head + "\n\n" + format_tasks(r.get("gorevler")) + ("\n\nPiyasa özeti:\n- " + "\n- ".join(notes) if notes else "")
            + ("\n\nŞimdi ne yapmalı:\n- " + "\n- ".join(guide) if guide else ""))


def format_analysis(r: dict) -> str:
    notes = r.get("piyasa_ozeti") or []
    return (r.get("ozet") or r.get("karar") or "") + ("\n\nPiyasa özeti:\n- " + "\n- ".join(notes) if notes else "")


def format_job(j: dict) -> str:
    st = j.get("state")
    if st == "running":
        return f"Eğitim sürüyor: {j.get('stage')} (%{int(100 * (j.get('progress') or 0))})"
    if st == "done":
        return "Eğitim bitti."
    if st == "failed":
        return "Eğitim başarısız: " + (j.get("error") or "")
    if st == "cancelled":
        return "Eğitim iptal edildi."
    return "Hazır."
