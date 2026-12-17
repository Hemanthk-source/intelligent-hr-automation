"""Intelligent HR Automation - simple base project.
Run with:  streamlit run app.py
"""
import sqlite3
from contextlib import closing
from datetime import date

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB = "hr.db"
LEAVE_QUOTA = 20       # paid leave days per year
AUTO_APPROVE_DAYS = 3  # short requests are approved automatically

FAQ = {
    "How many leaves do I get per year?": f"You get {LEAVE_QUOTA} paid leave days per year.",
    "How do I apply for leave?": "Open the Leave page, pick your name and dates, then submit.",
    "When is salary credited?": "Salary is credited on the last working day of the month.",
    "What are the office working hours?": "Office hours are 9:30 AM to 6:30 PM, Monday to Friday.",
    "Can I work from home?": "Work from home is allowed up to 2 days a week with manager approval.",
}


# ---------- Database ----------
def query(sql, params=()):
    with closing(sqlite3.connect(DB)) as con, con:
        return con.execute(sql, params).fetchall()


def table(sql):
    with closing(sqlite3.connect(DB)) as con:
        return pd.read_sql_query(sql, con)


def init_db():
    query("""CREATE TABLE IF NOT EXISTS employees(
        id INTEGER PRIMARY KEY, name TEXT, department TEXT, salary REAL)""")
    query("""CREATE TABLE IF NOT EXISTS leaves(
        id INTEGER PRIMARY KEY, emp_id INTEGER, start TEXT, end TEXT,
        days INTEGER, reason TEXT, status TEXT)""")


# ---------- Intelligent logic ----------
def screen_resumes(job_desc, skills, resumes):
    """Score = 60% required-skill match + 40% text similarity."""
    texts = [job_desc] + list(resumes.values())
    matrix = TfidfVectorizer(stop_words="english").fit_transform(texts)
    similarity = cosine_similarity(matrix[0:1], matrix[1:])[0]

    rows = []
    for (name, text), sim in zip(resumes.items(), similarity):
        found = [s for s in skills if s.lower() in text.lower()]
        skill_score = len(found) / len(skills) if skills else 0
        score = round((0.6 * skill_score + 0.4 * sim) * 100, 1)
        rows.append({"Candidate": name, "Score": score,
                     "Matched skills": ", ".join(found),
                     "Result": "Shortlist" if score >= 50 else "Review"})
    return pd.DataFrame(rows).sort_values("Score", ascending=False)


def decide_leave(emp_id, days):
    used = query("SELECT COALESCE(SUM(days),0) FROM leaves "
                 "WHERE emp_id=? AND status!='Rejected'", (emp_id,))[0][0]
    if used + days > LEAVE_QUOTA:
        return "Rejected"
    return "Approved" if days <= AUTO_APPROVE_DAYS else "Pending"


def chatbot(question):
    questions = list(FAQ)
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(questions)
    scores = cosine_similarity(vec.transform([question]), matrix)[0]
    best = scores.argmax()
    if scores[best] < 0.3:
        return "I am not sure about that. Please contact the HR team."
    return FAQ[questions[best]]


# ---------- Pages ----------
def dashboard():
    emp = table("SELECT * FROM employees")
    pending = query("SELECT COUNT(*) FROM leaves WHERE status='Pending'")[0][0]
    a, b, c = st.columns(3)
    a.metric("Employees", len(emp))
    b.metric("Pending leaves", pending)
    c.metric("Monthly payroll", f"₹{emp['salary'].sum():,.0f}")
    if not emp.empty:
        st.bar_chart(emp["department"].value_counts())
    else:
        st.info("Add employees to see the department chart.")


def employees():
    with st.form("add", clear_on_submit=True):
        name = st.text_input("Name")
        dept = st.selectbox("Department", ["HR", "IT", "Finance", "Sales"])
        salary = st.number_input("Monthly salary", min_value=0, step=1000)
        if st.form_submit_button("Add employee"):
            if name.strip():
                query("INSERT INTO employees(name,department,salary) VALUES(?,?,?)",
                      (name.strip(), dept, salary))
                st.success("Employee added.")
            else:
                st.error("Enter a name.")
    st.dataframe(table("SELECT * FROM employees"), hide_index=True)


def resume_screening():
    job = st.text_area("Job description")
    skills = st.text_input("Required skills (comma separated)", "Python, SQL")
    files = st.file_uploader("Upload resumes (.txt)", type="txt",
                             accept_multiple_files=True)
    if st.button("Screen resumes"):
        if not job.strip() or not files:
            st.error("Add a job description and at least one resume.")
            return
        resumes = {f.name: f.read().decode("utf-8", errors="ignore") for f in files}
        skill_list = [s.strip() for s in skills.split(",") if s.strip()]
        st.dataframe(screen_resumes(job, skill_list, resumes), hide_index=True)
        st.caption("Scores only assist HR. A person should make the hiring decision.")


def leave():
    people = {f"{i} - {n}": i for i, n in query("SELECT id,name FROM employees")}
    if not people:
        st.info("Add an employee first.")
        return
    who = st.selectbox("Employee", people)
    start = st.date_input("From", date.today())
    end = st.date_input("To", date.today())
    reason = st.text_input("Reason")
    if st.button("Submit request"):
        days = (end - start).days + 1  # calendar days
        if days < 1:
            st.error("'To' date must be on or after 'From' date.")
        else:
            status = decide_leave(people[who], days)
            query("INSERT INTO leaves(emp_id,start,end,days,reason,status) "
                  "VALUES(?,?,?,?,?,?)",
                  (people[who], str(start), str(end), days, reason, status))
            st.success(f"Request {status.lower()} ({days} day(s)).")

    st.subheader("Manager approval")
    for leave_id, name, days, why in query(
            "SELECT l.id,e.name,l.days,l.reason FROM leaves l "
            "JOIN employees e ON e.id=l.emp_id WHERE l.status='Pending'"):
        st.write(f"{name}: {days} days. Reason: {why}")
        yes, no = st.columns(2)
        for col, label, status in ((yes, "Approve", "Approved"), (no, "Reject", "Rejected")):
            if col.button(label, key=f"{label}{leave_id}"):
                query("UPDATE leaves SET status=? WHERE id=?", (status, leave_id))
                st.rerun()
    st.dataframe(table("SELECT * FROM leaves"), hide_index=True)


def assistant():
    q = st.chat_input("Ask an HR question")
    if q:
        st.chat_message("user").write(q)
        st.chat_message("assistant").write(chatbot(q))
    else:
        st.write("Try: How do I apply for leave?")


PAGES = {"Dashboard": dashboard, "Employees": employees,
         "Resume screening": resume_screening, "Leave": leave,
         "HR chatbot": assistant}

st.set_page_config(page_title="Intelligent HR Automation")
init_db()
choice = st.sidebar.radio("Menu", list(PAGES))
st.title(choice)
PAGES[choice]()
