from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
import os
from typing import Literal

app = FastAPI(title="Insurance Claim Priority API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Gemini API
# Set your API key as environment variable: GEMINI_API_KEY
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyB24J44VSl156k42m_tNtJfE3i2j0H65oY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# Pydantic models
class ClaimRequest(BaseModel):
    claim_reason: str
    additional_details: str = ""

class ClaimResponse(BaseModel):
    priority: Literal["Critical", "High", "Medium", "Low"]
    priority_level: int
    analysis: str
    recommendation: str

# Initialize Gemini model
def get_gemini_model():
    return genai.GenerativeModel('gemini-2.5-flash')

# Priority analysis prompt
PRIORITY_PROMPT = """You are an expert insurance claim analyst. Analyze the following insurance claim reason and determine its priority level.

Priority Levels:
1. Critical - Life-threatening situations, severe injuries, major property damage with immediate danger, total loss scenarios
2. High - Serious injuries requiring immediate medical attention, significant property damage, accidents with multiple parties
3. Medium - Minor to moderate injuries, moderate property damage, standard medical procedures
4. Low - Minor damages, routine claims, preventive care, small losses

Claim Reason: {claim_reason}
Additional Details: {additional_details}

Respond in the following format:
Priority: [Critical/High/Medium/Low]
Analysis: [Brief analysis of why this priority was assigned]
Recommendation: [What immediate actions should be taken]

Be concise and professional."""

@app.get("/")
async def root():
    return {
        "message": "Insurance Claim Priority API",
        "version": "1.0",
        "endpoints": {
            "/analyze-claim": "POST - Analyze insurance claim and get priority"
        }
    }

@app.post("/analyze-claim", response_model=ClaimResponse)
async def analyze_claim(request: ClaimRequest):
    """
    Analyze insurance claim reason and return priority level
    """
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY environment variable not set"
        )
    
    try:
        # Get Gemini model
        model = get_gemini_model()
        
        # Format prompt
        prompt = PRIORITY_PROMPT.format(
            claim_reason=request.claim_reason,
            additional_details=request.additional_details or "None"
        )
        
        # Generate response
        response = model.generate_content(prompt)
        response_text = response.text
        
        # Parse response
        lines = response_text.strip().split('\n')
        priority = "Medium"  # default
        analysis = ""
        recommendation = ""
        
        for line in lines:
            if line.startswith("Priority:"):
                priority_text = line.split(":", 1)[1].strip()
                # Extract priority word
                for p in ["Critical", "High", "Medium", "Low"]:
                    if p.lower() in priority_text.lower():
                        priority = p
                        break
            elif line.startswith("Analysis:"):
                analysis = line.split(":", 1)[1].strip()
            elif line.startswith("Recommendation:"):
                recommendation = line.split(":", 1)[1].strip()
        
        # If analysis or recommendation spans multiple lines, capture them
        if not analysis or not recommendation:
            current_section = None
            for line in lines:
                if line.startswith("Analysis:"):
                    current_section = "analysis"
                    analysis = line.split(":", 1)[1].strip() if ":" in line else ""
                elif line.startswith("Recommendation:"):
                    current_section = "recommendation"
                    recommendation = line.split(":", 1)[1].strip() if ":" in line else ""
                elif current_section == "analysis" and line.strip():
                    analysis += " " + line.strip()
                elif current_section == "recommendation" and line.strip():
                    recommendation += " " + line.strip()
        
        # Map priority to level
        priority_map = {
            "Critical": 1,
            "High": 2,
            "Medium": 3,
            "Low": 4
        }
        
        return ClaimResponse(
            priority=priority,
            priority_level=priority_map.get(priority, 3),
            analysis=analysis or "Analysis completed based on claim details.",
            recommendation=recommendation or "Please process according to standard procedures."
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error analyzing claim: {str(e)}"
        )

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "gemini_configured": bool(GEMINI_API_KEY)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000)