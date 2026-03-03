from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import features

app = FastAPI()

# Connect the features router
app.include_router(features.router)

# CORS configuration: allow the frontend to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    return {"message": "CrewAI Code Generation API is running!"}
