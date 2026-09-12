"""
Persistence API for SmartFace Attendance.

This backend does ONE job: store students (with their face descriptors)
and attendance records in a real database, and serve them back over a
documented REST API. Face recognition itself still happens entirely in
the browser via face-api.js - this backend never sees a camera frame or
an image, only the numeric descriptor arrays face-api.js already computed.

Why it's split this way: face-api.js runs against the *visitor's own*
webcam through browser APIs, which is what makes the deployed GitHub
Pages demo actually work for anyone who opens the link. A server-side
recognition backend (see /backend/main.py) would need the *server's*
webcam, which doesn't exist on a cloud host - fine for a local demo, not
for something you can hand a recruiter as a live link.

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Then open http://127.0.0.1:8000/docs
"""

import io
import json
from datetime import date as date_type, datetime

import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

import models
import schemas
from database import engine, get_db

models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="SmartFace Attendance API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _student_to_out(student: models.Student) -> dict:
    return {
        "id": student.id,
        "name": student.name,
        "group": student.group_name,
        "descriptors": [json.loads(d.vector_json) for d in student.descriptors],
    }


def _attendance_to_out(record: models.AttendanceRecord) -> dict:
    return {
        "id": record.id,
        "student_id": record.student_id,
        "name": record.student.name,
        "group": record.student.group_name,
        "date": record.date,
        "time": record.time,
    }


@app.post("/students", response_model=schemas.StudentOut, status_code=201)
def register_student(payload: schemas.StudentCreate, db: Session = Depends(get_db)):
    """
    Register a student, or add more face samples to an existing
    (name, group) pair - matches the "Capture 8 Photos" flow which can be
    called multiple times for the same student.
    """
    name = payload.name.strip()
    group = payload.group.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Student name is required")
    if not payload.descriptors:
        raise HTTPException(status_code=400, detail="At least one face descriptor is required")

    student = (
        db.query(models.Student)
        .filter_by(name=name, group_name=group)
        .first()
    )
    if not student:
        student = models.Student(name=name, group_name=group)
        db.add(student)
        db.flush()  # assigns student.id before we attach descriptors

    for vector in payload.descriptors:
        db.add(
            models.FaceDescriptor(
                student_id=student.id, vector_json=json.dumps(vector)
            )
        )

    db.commit()
    db.refresh(student)
    return _student_to_out(student)


@app.get("/students", response_model=list[schemas.StudentOut])
def list_students(group: str = "", db: Session = Depends(get_db)):
    """List all students (with descriptors, so the frontend can match
    against them), optionally filtered by group."""
    query = db.query(models.Student)
    if group:
        query = query.filter(models.Student.group_name.ilike(group))
    return [_student_to_out(s) for s in query.all()]


@app.post("/attendance", response_model=schemas.AttendanceOut, status_code=201)
def mark_attendance(payload: schemas.AttendanceCreate, db: Session = Depends(get_db)):
    """Mark a student present today. Rejects a duplicate for the same day -
    enforced by the database's UniqueConstraint, not just this check."""
    student = db.query(models.Student).filter_by(id=payload.student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="student not found")

    now = datetime.now()
    record = models.AttendanceRecord(
        student_id=student.id, date=now.date(), time=now.time().replace(microsecond=0)
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail=f"{student.name} is already marked present today",
        )
    db.refresh(record)
    return _attendance_to_out(record)


@app.get("/attendance/today", response_model=list[schemas.AttendanceOut])
def attendance_today(group: str = "", db: Session = Depends(get_db)):
    query = (
        db.query(models.AttendanceRecord)
        .join(models.Student)
        .filter(models.AttendanceRecord.date == date_type.today())
    )
    if group:
        query = query.filter(models.Student.group_name.ilike(group))
    return [_attendance_to_out(r) for r in query.all()]


@app.get("/attendance/matrix", response_model=schemas.MatrixOut)
def attendance_matrix(group: str = Query(...), db: Session = Depends(get_db)):
    """
    Present/absent matrix for a group: one column per date attendance was
    taken, one row per student who belongs to the group or has ever been
    marked present in it.
    """
    students = (
        db.query(models.Student).filter(models.Student.group_name.ilike(group)).all()
    )
    records = (
        db.query(models.AttendanceRecord)
        .join(models.Student)
        .filter(models.Student.group_name.ilike(group))
        .all()
    )

    all_students = {s.id: s.name for s in students}
    for r in records:
        all_students.setdefault(r.student_id, r.student.name)

    dates = sorted({r.date.isoformat() for r in records})
    present = {(r.student_id, r.date.isoformat()) for r in records}

    rows = []
    for student_id, name in sorted(all_students.items(), key=lambda kv: kv[1].lower()):
        row = {"Name": name}
        for d in dates:
            row[d] = "p" if (student_id, d) in present else "a"
        rows.append(row)

    return {"timestamps": dates, "rows": rows}


@app.get("/attendance/export")
def export_group_excel(group: str = Query(...), db: Session = Depends(get_db)):
    """Generate an Excel workbook for a group on demand from the database,
    rather than maintaining a separate file that could drift out of sync."""
    matrix = attendance_matrix(group=group, db=db)
    if not matrix["rows"]:
        raise HTTPException(status_code=404, detail="No attendance data for this group")

    df = pd.DataFrame(matrix["rows"])
    buffer = io.BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")
    buffer.seek(0)

    safe_group = "".join(c if c.isalnum() else "_" for c in group) or "group"
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename=Attendance_{safe_group}.xlsx"},
    )


@app.get("/export/all")
def export_all(db: Session = Depends(get_db)):
    """Full JSON dump of students and attendance - used by the 'Export
    Dataset' button as a backup/portability option."""
    students = db.query(models.Student).all()
    records = db.query(models.AttendanceRecord).all()
    return {
        "exported_at": datetime.now().isoformat(),
        "students": [_student_to_out(s) for s in students],
        "attendance": [_attendance_to_out(r) for r in records],
    }
