import os
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()


class ActionLever(BaseModel):
    factor: str = Field(..., description="Feature name to improve")
    current_value: str = Field(..., description="Student's current value")
    target_value: str = Field(..., description="Realistic target value")
    ml_predicted_gain_pts: float = Field(..., description="Exact point gain predicted by the Ridge ML model")
    practical_advice: str = Field(
        ...,
        description="Detailed 2-3 sentence tactical plan with exact routines, tools, and milestones to reach the target."
    )


class StudyActionGuide(BaseModel):
    performance_tier: str = Field(..., description="One of: Needs Immediate Support, Developing, On-Track, High-Achiever")
    headline: str = Field(
        ...,
        description="2-sentence executive diagnosis stating the current ML score, primary bottleneck, and projected score if top levers are achieved."
    )
    top_levers: List[ActionLever] = Field(..., description="Top 3 highest-ROI improvements backed by ML simulation")
    weekly_plan: List[str] = Field(
        ...,
        description=(
            "7 detailed roadmap items covering: (1) Mon-Tue core focus, (2) Wed-Thu active practice, "
            "(3) Friday review & tutoring prep, (4) Saturday timed mock/recall, (5) Sunday audit & reset, "
            "(6) Week 2-3 habit milestone, and (7) Resource/environment optimization tailored to Internet_Access and Access_to_Resources."
        )
    )
    encouragement_note: str = Field(..., description="Specific, motivating closing note referencing the student's strengths.")


def compute_what_if_levers(model, student_dict: Dict[str, Any], base_score: float) -> List[Dict[str, Any]]:
    scenarios = []

    if student_dict["Attendance"] < 95:
        target_att = min(100, student_dict["Attendance"] + 10)
        mod = {**student_dict, "Attendance": target_att}
        gain = float(model.predict(pd.DataFrame([mod]))[0]) - base_score
        scenarios.append({
            "factor": "Attendance",
            "current": f"{student_dict['Attendance']}%",
            "target": f"{target_att}%",
            "gain_pts": round(gain, 2),
        })

    if student_dict["Hours_Studied"] < 35:
        target_hrs = min(40, student_dict["Hours_Studied"] + 5)
        mod = {**student_dict, "Hours_Studied": target_hrs}
        gain = float(model.predict(pd.DataFrame([mod]))[0]) - base_score
        scenarios.append({
            "factor": "Hours_Studied",
            "current": f"{student_dict['Hours_Studied']} hrs/wk",
            "target": f"{target_hrs} hrs/wk",
            "gain_pts": round(gain, 2),
        })

    if student_dict["Tutoring_Sessions"] < 4:
        target_tut = student_dict["Tutoring_Sessions"] + 1
        mod = {**student_dict, "Tutoring_Sessions": target_tut}
        gain = float(model.predict(pd.DataFrame([mod]))[0]) - base_score
        scenarios.append({
            "factor": "Tutoring_Sessions",
            "current": f"{student_dict['Tutoring_Sessions']}/mo",
            "target": f"{target_tut}/mo",
            "gain_pts": round(gain, 2),
        })

    if student_dict["Access_to_Resources"] != "High":
        mod = {**student_dict, "Access_to_Resources": "High"}
        gain = float(model.predict(pd.DataFrame([mod]))[0]) - base_score
        scenarios.append({
            "factor": "Access_to_Resources",
            "current": student_dict["Access_to_Resources"],
            "target": "High",
            "gain_pts": round(gain, 2),
        })

    if student_dict["Motivation_Level"] != "High":
        mod = {**student_dict, "Motivation_Level": "High"}
        gain = float(model.predict(pd.DataFrame([mod]))[0]) - base_score
        scenarios.append({
            "factor": "Motivation_Level",
            "current": student_dict["Motivation_Level"],
            "target": "High",
            "gain_pts": round(gain, 2),
        })

    if student_dict["Parental_Involvement"] != "High":
        mod = {**student_dict, "Parental_Involvement": "High"}
        gain = float(model.predict(pd.DataFrame([mod]))[0]) - base_score
        scenarios.append({
            "factor": "Parental_Involvement",
            "current": student_dict["Parental_Involvement"],
            "target": "High",
            "gain_pts": round(gain, 2),
        })

    scenarios.sort(key=lambda x: x["gain_pts"], reverse=True)
    return scenarios[:3]


def generate_enhancement_guide(
    student_dict: Dict[str, Any],
    predicted_score: float,
    levers: List[Dict[str, Any]],
) -> StudyActionGuide:
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add GOOGLE_API_KEY=your_key to your .env file.")

    projected_score = round(min(100.0, predicted_score + sum(l["gain_pts"] for l in levers)), 2)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.35,
    )
    structured_llm = llm.with_structured_output(StudyActionGuide)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an elite academic strategist and data-driven study coach. "
            "You receive a student's 12-feature profile, their exact ML-predicted Exam_Score "
            "(from a 96.01%-Adjusted-R² Ridge pipeline), and the top 3 counterfactual 'What-If' "
            "levers computed by that exact ML model.\n\n"
            "Rules:\n"
            "1. Never invent or alter the ML score or ml_predicted_gain_pts values.\n"
            "2. Make every recommendation hyper-specific to the student's actual numbers "
            "(e.g., reference their exact Hours_Studied, Attendance %, Previous_Scores, "
            "Tutoring_Sessions, Access_to_Resources, and Internet_Access).\n"
            "3. In weekly_plan, output a rich 7-step roadmap (Mon–Tue, Wed–Thu, Fri, Sat, Sun, "
            "Week 2–3 Milestone, and Environment/Resource Strategy) with concrete hour allocations "
            "and study techniques (active recall, spaced repetition, error logs)."
        ),
        (
            "human",
            "Student Profile:\n{profile}\n\n"
            "Current ML-Predicted Exam Score: {score:.2f} / 100\n"
            "Projected Score if Top 3 Levers Achieved: {projected:.2f} / 100\n\n"
            "Top ML-Simulated What-If Levers:\n{levers}\n\n"
            "Generate a detailed, high-impact StudyActionGuide roadmap."
        ),
    ])

    chain = prompt | structured_llm
    return chain.invoke({
        "profile": str(student_dict),
        "score": predicted_score,
        "projected": projected_score,
        "levers": str(levers),
    })