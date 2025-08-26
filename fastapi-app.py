from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import asyncio
from rag_recipe_assistant import RAGRecipeAssistant
import pandas as pd
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import asyncio

############################## DATA MODELS ##############################
# Request models
class IngredientsRequest(BaseModel):
    ingredients: list[str]

class RecipeRequest(BaseModel):
    recipe_name: str

# Response models
class RecipeRecommendation(BaseModel):
    title: str
    sources_used: str
    recipe_ingredients: List[str]
    generated_response: str

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

####################### FASTAPI APP INITIALIZATION #######################
# Initialize FastAPI app
app = FastAPI(
    title="RAG Recipe Assistant API", 
    version="1.0.0",
    description="API for recipe recommendations, cooking instructions, and ingredient requirements"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

####################### RAG RECIPE ASSISTANT INITIALIZATION ###############
# Global variables for lazy initialization
rag_assistant = None
dataset = None

def get_rag_assistant():
    """Lazy initialization of RAG assistant to avoid memory issues during imports"""
    global rag_assistant
    if rag_assistant is None:
        print("Initializing RAG Recipe Assistant...")
        rag_assistant = RAGRecipeAssistant(
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # Smaller, faster model
            vector_db_path="recipe_vector_db",
            top_k=5,
            llm_model="gpt-4.1-nano",
            temperature=0.7
        )
        print("RAG Assistant initialized successfully")
    return rag_assistant

def get_dataset():
    """Lazy initialization of dataset"""
    global dataset
    if dataset is None:
        print("Loading dataset...")
        try:
            dataset = pd.read_csv("dataset/full_dataset.csv", index_col=0)
            print(f"Dataset loaded successfully: {len(dataset)} recipes")
        except FileNotFoundError:
            print("Warning: Dataset file not found. Some endpoints may not work.")
            dataset = None
        except Exception as e:
            print(f"Warning: Could not load dataset: {e}")
            dataset = None
    return dataset

############################### API ENDPOINTS ###############################
@app.get("/")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "RAG Recipe Assistant API is running"}

@app.get("/api/v1/status")
async def get_status():
    """Get vector store status"""
    try:
        assistant = get_rag_assistant()
        # This method doesn't exist yet, so let's create a simple status check
        return {"status": "ready", "message": "RAG Assistant is available"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector store error: {str(e)}")

@app.post("/api/v1/recipe_recommendations", response_model=RecipeRecommendation)
async def get_recipe_recommendations(request: IngredientsRequest):
    """Get recipe recommendations based on ingredients"""
    try:
        # Get assistant and run in thread pool to avoid blocking
        assistant = get_rag_assistant()
        result = await asyncio.to_thread(assistant.recommend_recipes, request.ingredients)
        recommendations = RecipeRecommendation(
            title=result.title,
            sources_used=result.sources_used,
            recipe_ingredients=result.recipe_ingredients,
            generated_response=result.generated_response
        )
        return recommendations
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting recipe recommendations: {str(e)}")

@app.get("/api/v1/process_large_dataset")
async def process_large_dataset():
    """Process a large dataset"""
    try:
        dataset = get_dataset()
        if dataset is None:
            raise HTTPException(status_code=500, detail="Dataset not available")
        
        # Get assistant and run in thread pool to avoid blocking
        assistant = get_rag_assistant()
        result = await asyncio.to_thread(assistant.process_large_dataset, dataset)
        return {"status": "processed", "details": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing large dataset: {str(e)}")

@app.post("/api/v1/cooking_instructions", response_model=RecipeRecommendation)
async def get_cooking_instructions(request: RecipeRequest):
    try:
        # Get assistant and run in thread pool to avoid blocking
        assistant = get_rag_assistant()
        result = await asyncio.to_thread(assistant.rag_cooking_instructions, request.recipe_name)
        instructions = RecipeRecommendation(
            title=result.title,
            sources_used=result.sources_used,
            recipe_ingredients=result.recipe_ingredients,
            generated_response=result.generated_response
        )
        return instructions
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting cooking instructions: {str(e)}")

@app.post("/api/v1/required_ingredients", response_model=RecipeRecommendation)
async def get_required_ingredients(request: RecipeRequest):
    try:
        # Get assistant and run in thread pool to avoid blocking
        assistant = get_rag_assistant()
        result = await asyncio.to_thread(assistant.rag_required_ingredients, request.recipe_name)
        ingredients = RecipeRecommendation(
            title=result.title,
            sources_used=result.sources_used,
            recipe_ingredients=result.recipe_ingredients,
            generated_response=result.generated_response
        )
        return ingredients
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting required ingredients: {str(e)}")


if __name__ == "__main__":
    print("Starting RAG Recipe Assistant API server...")
    print("API will be available at: http://localhost:8000")
    print("API documentation at: http://localhost:8000/docs")
    
    # Disable reload in Docker/production environments
    import os
    reload_enabled = os.getenv("ENVIRONMENT", "development") == "development"
    uvicorn.run("fastapi-app:app", host="0.0.0.0", port=8000, reload=reload_enabled)
