"""
RAG-based Recipe Assistant

This module implements Retrieval Augmented Generation (RAG) for recipe assistance.
Combines vector similarity search with LLM generation for more accurate, 
context-aware recipe recommendations and cooking assistance.

Author: Recipe Assistant
Date: August 2025
"""

import os
import pandas as pd
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import json
from pathlib import Path

# LangChain imports for OpenAI integration and tracing
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
# from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# LangSmith tracing setup
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "recipe-rag-assistant" 
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

class RagOutput(BaseModel):
    """Expected response from RAG assistant"""
    recipe_title: str = Field(..., description="Title of the selected recipe")
    ingredients: List[str] = Field(..., description="List of ingredients for the recipe")
    generated_response: str = Field(..., description="Generated response from the model")
    sources_used: str = Field(..., description="Source used for generating the response")

class VectorRecord(BaseModel):
    """Standard vector database record structure (compatible with Pinecone, PostgreSQL, etc.)"""
    id: str = Field(..., description="Unique identifier for the vector record")
    values: List[float] = Field(..., description="Embedding vector as list of floats")
    metadata: Dict[str, Any] = Field(..., description="Associated metadata and recipe information")

class SearchResult(BaseModel):
    """Standardized search result from vector similarity search"""
    recipe_id: str = Field(..., description="Recipe identifier")
    title: str = Field(..., description="Recipe title")
    similarity_score: float = Field(..., description="Similarity score (0-1)")
    search_type: str = Field(..., description="Type of search: title, ingredients, or hybrid")
    content: str = Field(..., description="The content that was matched")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional recipe information")

class RAGResponse(BaseModel):
    """Response from RAG system combining retrieval and generation"""
    query: str = Field(..., description="Original user query")
    retrieved_recipes: List[SearchResult] = Field(..., description="Similar recipes found")
    title: str = Field(..., description="Title of the selected recipe")
    recipe_ingredients: List[str] = Field(..., description="List of ingredients for the recipe")
    generated_response: str = Field(..., description="LLM-generated response")
    sources_used: str = Field(..., description="Recipe title used for generation")
    confidence_score: float = Field(..., description="Confidence in the response (0-1)")
    reasoning: str = Field(..., description="Explanation of how the response was generated")

class RAGRecipeAssistant:
    """
    Production-ready RAG recipe assistant with LangChain integration and LangSmith tracing.
    
    Features:
    1. Standard vector record format compatible with Pinecone/PostgreSQL/etc.
    2. Incremental embedding creation for large datasets
    3. LangChain integration with OpenAI for generation
    4. LangSmith tracing for observability and debugging
    5. Pydantic models for type safety and validation
    6. Separate title and NER embeddings with unified metadata
    """
    
    def __init__(
        self, 
        embedding_model: str = "all-MiniLM-L6-v2",
        vector_db_path: str = "vector_db",
        top_k: int = 5,
        llm_model: str = "gpt-4.1-nano",
        temperature: float = 0.7
    ):
        """
        Initialize RAG Recipe Assistant with LangChain and LangSmith integration
        
        Args:
            embedding_model: HuggingFace model name for embeddings
            vector_db_path: Path to store/load FAISS index and metadata
            top_k: Number of similar recipes to retrieve
            llm_model: OpenAI model for generation
            temperature: LLM temperature for generation
        """
        self.embedding_model_name = embedding_model
        self.vector_db_path = Path(vector_db_path)
        self.top_k = top_k
        
        # Initialize embedding model with local caching
        local_model_existence = False
        for fold in os.walk('./models'):
            if self.embedding_model_name.replace('/','--') in fold[0]:
                local_model_existence = True
        if not local_model_existence:
            print(f"Loading embedding model: {embedding_model}")
            os.makedirs("./models", exist_ok=True)  # Fixed: added exist_ok=True
            self.embedding_model = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={'device': 'cpu'},  
                encode_kwargs={'normalize_embeddings': True} 
            )
        else:
            print(f"Loading local embedding model: {embedding_model}")
            self.embedding_model = HuggingFaceEmbeddings(
                model_name=embedding_model,
                cache_folder="./models",  # Cache models locally
                model_kwargs={'device': 'cpu'},  # Explicitly use CPU for compatibility
                encode_kwargs={'normalize_embeddings': True}  # Normalize for better similarity scores
            )
        self.embedding_dim = 384  # Default for MiniLM models
        
        # Initialize LangChain components with LangSmith tracing
        self._initialize_langchain_components(llm_model, temperature)
        
        # Initialize FAISS indices (separate for title and NER)
        self.title_index = None
        self.ner_index = None
        self.title_vector_store = None
        self.ner_vector_store = None
    
    def _initialize_langchain_components(self, llm_model: str, temperature: float) -> None:
        """Initialize LangChain components with tracing enabled"""
        
        # Initialize OpenAI chat model with LangSmith tracing
        self.llm = ChatOpenAI(
            model=llm_model,
            temperature=temperature,
        )

        # Bind tools for structured output - IMPORTANT: assign back to self.llm
        self.llm = self.llm.bind_tools([RagOutput], strict=True)
        
        # Create prompt template for RAG responses
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert chef and cooking assistant. Use the provided recipe information to answer the user's question about cooking and recipes.

Context Recipes:
{context}

Guidelines:
0. Select only one most relevant recipe for the user's question.
1. Base your answer only on the provided recipes.
2. If the question asks for a recipe, provide clear ingredients and step-by-step instructions.
3. If asking about ingredients, suggest recipes from the context that use those ingredients.
4. Be helpful and provide cooking tips when relevant.
5. If the provided recipes don't fully answer the question, say that cannot suggest anything.
6. Always mention which specific recipe you're referencing.

IMPORTANT: You MUST use the RagOutput tool to structure your response with:
- recipe_title: The title of the recipe you're recommending
- ingredients: List of ingredients from the recipe
- generated_response: Your detailed cooking advice and instructions
- sources_used: The recipe title you used as source

Format your response using the RagOutput tool."""),
            ("human", "{question}")
        ])
        
        # Create the RAG chain with tracing
        self.rag_chain = (
            {
                "context": RunnableLambda(self._format_context_recipes),
                "question": RunnableLambda(lambda x: x["question"])
            }
            | self.rag_prompt 
            | self.llm
            | RunnableLambda(self._parse_llm_response)
        ).with_config({"run_name": "recipe_rag_chain"})
    
    def _format_context_recipes(self, input_data: Dict[str, Any]) -> str:
        """Format retrieved recipes for LLM context"""
        recipes = input_data.get("retrieved_recipes", [])
        
        if not recipes:
            return "No relevant recipes found in the database."
        
        context_parts = []
        for i, recipe in enumerate(recipes, 1):
            recipe_info = recipe.metadata
            
            context_part = f"""Recipe {i}: {recipe.title}
Ingredients: {recipe_info.get('ingredients', 'Not available')}
Directions: {recipe_info.get('directions', 'Not available')}
Source: {recipe_info.get('source', 'Unknown')}
Similarity Score: {recipe.similarity_score:.3f}
---"""
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    # def _parse_llm_response(self, llm_output) -> str:
    #     """Parse LLM response and extract content"""
    #     if hasattr(llm_output, 'content'):
    #         return llm_output.content
    #     return str(llm_output)
    
    def _parse_llm_response(self, llm_output) -> RagOutput:
        """Parse LLM response and extract structured tool call"""
        try:
            # Check if the response contains tool calls
            if hasattr(llm_output, 'tool_calls') and llm_output.tool_calls:
                # Extract the first tool call (should be RagOutput)
                tool_call = llm_output.tool_calls[0]
                if tool_call['name'] == 'RagOutput':
                    # Create RagOutput from the tool call arguments
                    return RagOutput(**tool_call['args'])
            
            # Fallback: if no tool calls, create a default RagOutput
            content = llm_output.content if hasattr(llm_output, 'content') else str(llm_output)
            return RagOutput(
                recipe_title="No specific recipe selected",
                ingredients=[],
                generated_response=content,
                sources_used="Assistant response"
            )
            
        except Exception as e:
            print(f"Warning: Failed to parse structured output: {e}")
            # Fallback response
            return RagOutput(
                recipe_title="Error in response parsing",
                ingredients=[],
                generated_response="I apologize, but I encountered an error processing your request.",
                sources_used="Error handler"
            )
        
    def create_vector_record(self, recipe_data: Dict[str, Any], embedding_type: str) -> None:
        """
        Create and add a vector record to the appropriate vector store.
        
        Args:
            recipe_data: Full recipe information from DataFrame row
            embedding_type: "title" or "ner"
        """
        recipe_id = str(recipe_data.get('id', recipe_data.name if hasattr(recipe_data, 'name') else 'unknown'))
        
        # Create embedding based on type
        if embedding_type == "title":
            content = recipe_data.get('title', '')
            record_id = f"{recipe_id}_title"
        elif embedding_type == "ner":
            content = recipe_data.get('NER', '')
            record_id = f"{recipe_id}_ner"
        else:
            raise ValueError(f"Invalid embedding_type: {embedding_type}")
        
        # Prepare metadata (include full recipe context)
        metadata = {
            "recipe_id": recipe_id,
            "type": embedding_type,
            "content": content,
            "title": recipe_data.get('title', ''),
            "ner": recipe_data.get('NER', ''),
            "ingredients": recipe_data.get('ingredients', ''),
            "directions": recipe_data.get('directions', ''),
            "source": recipe_data.get('source', ''),
            # Add any other fields from the original dataset
            **{k: v for k, v in recipe_data.items() 
               if k not in ['title', 'NER', 'ingredients', 'directions', 'source']}
        }
        
        document = Document(
            page_content=str(content),
            metadata=metadata
        )

        # Initialize vector stores if needed
        if embedding_type == "title":
            if self.title_vector_store is None:
                self.title_vector_store = FAISS.from_documents([document], self.embedding_model)
            else:
                self.title_vector_store.add_documents([document], ids=[record_id])
        elif embedding_type == "ner":
            if self.ner_vector_store is None:
                self.ner_vector_store = FAISS.from_documents([document], self.embedding_model)
            else:
                self.ner_vector_store.add_documents([document], ids=[record_id])
    
    def ask_recipe_question(self, question: str, search_type: str = "hybrid") -> RAGResponse:
        """
        Main RAG interface: retrieve relevant recipes and generate response using LLM.
        This method includes full LangSmith tracing for observability.
        
        Args:
            question: User's cooking/recipe question
            search_type: "title", "ingredients", or "hybrid"
            
        Returns:
            RAGResponse with retrieved recipes and generated answer
        """
        # Load vector stores if not already loaded
        if not self.ner_vector_store or not self.title_vector_store:
            self.load_vector_db()

        # Step 1: Retrieve relevant recipes (traced automatically)
        if search_type == "title":
            retrieved_recipes = self._search_by_title_pydantic(question)
        elif search_type == "ingredients":
            retrieved_recipes = self._search_by_ingredients_pydantic(question)
        else:  # hybrid
            retrieved_recipes = self._hybrid_search_pydantic(question)
        
        # Step 2: Generate response using LangChain (automatically traced)
        if not retrieved_recipes:
            return RAGResponse(
                query=question,
                retrieved_recipes=[],
                title="",
                recipe_ingredients=[],
                generated_response="I couldn't find any relevant recipes in the database for your question. Could you try a different search term or ask about a different type of dish?",
                sources_used="",
                confidence_score=0.0,
                reasoning="No recipes found in vector database"
            )
        
        # Prepare input for LLM chain
        chain_input = {
            "question": question,
            "retrieved_recipes": retrieved_recipes
        }
        
        # Invoke the RAG chain (LangSmith traces this automatically)
        response = self.rag_chain.invoke(chain_input)
        
        # Calculate confidence based on similarity scores
        avg_similarity = sum(r.similarity_score for r in retrieved_recipes) / len(retrieved_recipes)
        confidence_score = min(avg_similarity * 1.2, 1.0)  # Boost confidence slightly
        
        return RAGResponse(
            query=question,
            retrieved_recipes=retrieved_recipes,
            title=response.recipe_title,
            recipe_ingredients=response.ingredients,
            generated_response=response.generated_response,
            sources_used=response.sources_used,
            confidence_score=confidence_score,
            reasoning=f"Found {len(retrieved_recipes)} relevant recipes using {search_type} search. Average similarity: {avg_similarity:.3f}"
        )

    def _search_by_title_pydantic(self, query: str, top_k: Optional[int] = None, score_threshold: float = 0.5) -> List[SearchResult]:
        """Search recipes by title similarity, returning Pydantic models"""
        if not self.title_vector_store:
            return []
        
        k = top_k or self.top_k
        
        # Use similarity_search_with_score to get actual similarity scores
        results_with_scores = self.title_vector_store.similarity_search_with_score(query, k=k)
        
        search_results = []
        for doc, score in results_with_scores:
            # Convert distance to similarity (lower distance = higher similarity)
            # For L2 distance, we normalize it differently
            similarity_score = max(0, 1 / (1 + score))  # Convert distance to similarity
            
            if similarity_score > score_threshold and doc.metadata.get("type") == "title":
                result = SearchResult(
                    recipe_id=doc.metadata["recipe_id"],
                    title=doc.metadata["title"],
                    similarity_score=similarity_score,
                    search_type="title",
                    content=doc.metadata["content"],
                    metadata=doc.metadata
                )
                search_results.append(result)
        
        # If no results with strict filtering, return top results anyway
        if not search_results and results_with_scores:
            for doc, score in results_with_scores[:3]:  # Top 3
                if doc.metadata.get("type") == "title":
                    similarity_score = max(0, 1 / (1 + score))
                    result = SearchResult(
                        recipe_id=doc.metadata["recipe_id"],
                        title=doc.metadata["title"],
                        similarity_score=similarity_score,
                        search_type="title",
                        content=doc.metadata["content"],
                        metadata=doc.metadata
                    )
                    search_results.append(result)
        
        return search_results

    def _search_by_ingredients_pydantic(self, query: str, top_k: Optional[int] = None, score_threshold: float = 0.5) -> List[SearchResult]:
        """Search recipes by ingredient similarity, returning Pydantic models"""
        if not self.ner_vector_store:
            return []
        
        k = top_k or self.top_k
        
        # Use similarity_search_with_score to get actual similarity scores
        results_with_scores = self.ner_vector_store.similarity_search_with_score(query, k=k)
        
        search_results = []
        for doc, score in results_with_scores:
            # Convert distance to similarity (lower distance = higher similarity)
            similarity_score = max(0, 1 / (1 + score))  # Convert distance to similarity
            
            if similarity_score > score_threshold and doc.metadata.get("type") == "ner":
                result = SearchResult(
                    recipe_id=doc.metadata["recipe_id"],
                    title=doc.metadata["title"],
                    similarity_score=similarity_score,
                    search_type="ingredients",
                    content=doc.metadata["content"],
                    metadata=doc.metadata
                )
                search_results.append(result)
        
        # If no results with strict filtering, return top results anyway
        if not search_results and results_with_scores:
            for doc, score in results_with_scores[:3]:  # Top 3
                if doc.metadata.get("type") == "ner":
                    similarity_score = max(0, 1 / (1 + score))
                    result = SearchResult(
                        recipe_id=doc.metadata["recipe_id"],
                        title=doc.metadata["title"],
                        similarity_score=similarity_score,
                        search_type="ingredients",
                        content=doc.metadata["content"],
                        metadata=doc.metadata
                    )
                    search_results.append(result)
        
        return search_results
    
    def _hybrid_search_pydantic(self, query: str, alpha: float = 0.7) -> List[SearchResult]:
        """Hybrid search combining title and ingredient similarity, returning Pydantic models"""
        # Get results from both searches
        title_results = self._search_by_title_pydantic(query, self.top_k * 2)
        ingredient_results = self._search_by_ingredients_pydantic(query, self.top_k * 2)
        
        # Combine and re-rank
        combined_scores = {}
        
        # Add title scores
        for result in title_results:
            recipe_id = result.recipe_id
            combined_scores[recipe_id] = {
                'result': result,
                'title_score': result.similarity_score,
                'ingredient_score': 0.0
            }
        
        # Add ingredient scores
        for result in ingredient_results:
            recipe_id = result.recipe_id
            if recipe_id in combined_scores:
                combined_scores[recipe_id]['ingredient_score'] = result.similarity_score
            else:
                combined_scores[recipe_id] = {
                    'result': result,
                    'title_score': 0.0,
                    'ingredient_score': result.similarity_score
                }
        
        # Calculate hybrid scores and create final results
        final_results = []
        for recipe_id, data in combined_scores.items():
            hybrid_score = (alpha * data['title_score'] + 
                          (1 - alpha) * data['ingredient_score'])
            
            # Create new SearchResult with hybrid score
            result = SearchResult(
                recipe_id=data['result'].recipe_id,
                title=data['result'].title,
                similarity_score=hybrid_score,
                search_type="hybrid",
                content=data['result'].content,
                metadata=data['result'].metadata
            )
            final_results.append(result)
        
        # Sort by hybrid score and return top_k
        final_results.sort(key=lambda x: x.similarity_score, reverse=True)
        return final_results[:self.top_k]
    
    def record_exists(self, record_id: str) -> bool:
        """Check if a record already exists in the vector store"""
        # For simplicity, we'll track this in a lightweight set
        if not hasattr(self, '_processed_ids'):
            self._processed_ids = set()
        return record_id in self._processed_ids
    
    def _mark_record_processed(self, record_id: str) -> None:
        """Mark a record as processed"""
        if not hasattr(self, '_processed_ids'):
            self._processed_ids = set()
        self._processed_ids.add(record_id)
    
    def _get_vector_db_size(self) -> int:
        """Get the total number of vectors in both stores"""
        size = 0
        if self.title_vector_store and hasattr(self.title_vector_store, 'index'):
            size += self.title_vector_store.index.ntotal
        if self.ner_vector_store and hasattr(self.ner_vector_store, 'index'):
            size += self.ner_vector_store.index.ntotal
        return size
    
    def add_recipes_to_vector_db(self, recipes: List[Dict[str, Any]], batch_size: int = 32) -> Dict[str, int]:
        """
        Add recipes to vector database incrementally with existence checking.
        
        Args:
            recipes: List of recipe dictionaries
            batch_size: Number of recipes to process at once
            
        Returns:
            Dictionary with statistics about what was added
        """
        self.vector_db_path.mkdir(exist_ok=True)
        stats_path = self.vector_db_path / 'stats.json'
        if stats_path.exists():
            with open(stats_path, 'r') as f:
                stats = json.load(f)
        else:
            stats = {
                "processed": 0,
                "added_title": 0,
                "added_ner": 0,
                "skipped_title": 0,
                "skipped_ner": 0
            }
        
        print(f"Processing {len(recipes)} recipes for vector database...")
        
        for i, recipe_data in enumerate(recipes):
            recipe_id = str(recipe_data.get('id', i))
            
            # Check and create title embedding
            title_record_id = f"{recipe_id}_title"
            if not self.record_exists(title_record_id):
                self.create_vector_record(recipe_data, "title")
                self._mark_record_processed(title_record_id)
                stats["added_title"] += 1
            else:
                stats["skipped_title"] += 1
            
            # Check and create NER embedding  
            ner_record_id = f"{recipe_id}_ner"
            if not self.record_exists(ner_record_id):
                self.create_vector_record(recipe_data, "ner")
                self._mark_record_processed(ner_record_id)
                stats["added_ner"] += 1
            else:
                stats["skipped_ner"] += 1
            
            stats["processed"] += 1
        
        # Save to disk
        self.save_vector_db()
        
        print(f"✅ Added {stats['added_title']} title + {stats['added_ner']} NER embeddings")
        print(f"⏭️  Skipped {stats['skipped_title']} title + {stats['skipped_ner']} NER (already exist)")

        # Save stats for future runs
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
            
        return stats
    
    # def create_embeddings(self, dataset: pd.DataFrame, batch_size: int = 32) -> None:
    #     """
    #     Create embeddings for all recipes in dataset (legacy method for compatibility).
    #     Now uses the incremental approach internally.
    #     """
    #     print(f"Creating embeddings for {len(dataset)} recipes using incremental approach...")
        
    #     # Convert DataFrame to list of dictionaries
    #     recipes = []
    #     for idx, row in dataset.iterrows():
    #         recipe_dict = row.to_dict()
    #         recipe_dict['id'] = str(idx)
    #         recipes.append(recipe_dict)
        
    #     # Use incremental approach
    #     self.add_recipes_to_vector_db(recipes, batch_size=batch_size)
    
    
    def process_large_dataset(
        self, 
        df: pd.DataFrame, 
        query_filter: Optional[Dict[str, Any]] = None,
        max_recipes: int = 100,
        batch_size: int = 32
    ) -> Dict[str, Any]:
        """
        Smart incremental approach for processing large datasets.
        
        This method implements the exact functionality requested:
        1. Search specific recipes in DataFrame
        2. Only creates embeddings for recipes not already in vector DB
        3. Processes in batches (e.g., 32 recipes at a time)
        4. Automatically saves progress to disk
        
        Args:
            df: Full recipe dataset
            query_filter: Dictionary for filtering (e.g., {"ingredients": "chicken"})
            max_recipes: Maximum number of recipes to process (default: 1000)
            batch_size: Number of recipes to process at once (default: 32)
            
        Returns:
            Dictionary with processing statistics and results
            
        Example:
            # Smart incremental approach
            chicken_recipes = rag_assistant.process_large_dataset(
                df, 
                query_filter={"ingredients": "chicken"},
                max_recipes=1000  # Manageable batch
            )
        """
        print(f"🚀 Starting smart incremental processing of large dataset...")
        print(f"📊 Dataset size: {len(df)} total recipes")
        
        # Step 1: Search specific recipes in DataFrame
        if query_filter:
            print(f"🔍 Applying filters: {query_filter}")
            filtered_df = df.copy()
            
            for column, value in query_filter.items():
                if column in filtered_df.columns:
                    if isinstance(value, str):
                        # String contains search
                        filtered_df = filtered_df[
                            filtered_df[column].astype(str).str.contains(value, case=False, na=False)
                        ]
                    else:
                        # Exact match
                        filtered_df = filtered_df[filtered_df[column] == value]
            
            print(f"✅ Found {len(filtered_df)} recipes matching filters")
        else:
            print("📋 No filters applied, processing entire dataset")
            filtered_df = df.copy()
        
        # Limit to manageable batch size
        if len(filtered_df) > max_recipes:
            print(f"⚡ Limiting to {max_recipes} recipes for this batch")
            filtered_df = filtered_df.sample(n=max_recipes)
        
        # Convert to list of dictionaries for processing
        recipes_to_process = []
        for idx, row in filtered_df.iterrows():
            recipe_dict = row.to_dict()
            recipe_dict['id'] = str(idx)  # Use DataFrame index as ID
            recipes_to_process.append(recipe_dict)
        
        # Step 2-4: Only creates embeddings for new recipes, processes in batches, saves progress
        print(f"🔄 Processing {len(recipes_to_process)} recipes in batches of {batch_size}")
        print("   ⚡ Only creating embeddings for recipes not already in vector DB")
        print("   💾 Automatically saving progress to disk")
        
        processing_stats = self.add_recipes_to_vector_db(recipes_to_process, batch_size=batch_size)
        
        # Prepare comprehensive results
        vector_db_size = self._get_vector_db_size()
        results = {
            "success": True,
            "total_recipes_in_dataset": len(df),
            "recipes_after_filtering": len(filtered_df),
            "recipes_processed": len(recipes_to_process),
            "processing_stats": processing_stats,
            "vector_db_size": vector_db_size,
            "filters_applied": query_filter or {},
            "batch_size_used": batch_size
        }
        
        print(f"🎉 Smart incremental processing completed!")
        print(f"📈 Vector DB now contains {vector_db_size} total records")
        print(f"✨ Added {processing_stats['added_title']} title + {processing_stats['added_ner']} NER embeddings")
        print(f"⏭️  Skipped {processing_stats['skipped_title']} + {processing_stats['skipped_ner']} existing records")
        
        return results
    
    def save_vector_db(self) -> None:
        """Save LangChain FAISS vector stores to disk"""
        self.vector_db_path.mkdir(exist_ok=True)
        
        if self.title_vector_store is not None:
            self.title_vector_store.save_local(str(self.vector_db_path / "title_vector_store"))
        if self.ner_vector_store is not None:
            self.ner_vector_store.save_local(str(self.vector_db_path / "ner_vector_store"))
        
        # Save processed IDs for incremental loading
        if hasattr(self, '_processed_ids'):
            with open(self.vector_db_path / "processed_ids.json", 'w') as f:
                json.dump(list(self._processed_ids), f, indent=2)
        
        # Save config
        config = {
            'embedding_model': self.embedding_model_name,
            'embedding_dim': self.embedding_dim,
            'vector_db_size': self._get_vector_db_size(),
            'has_title_store': self.title_vector_store is not None,
            'has_ner_store': self.ner_vector_store is not None
        }
        with open(self.vector_db_path / "config.json", 'w') as f:
            json.dump(config, f, indent=2)
    
    def load_vector_db(self) -> bool:
        """Load LangChain FAISS vector stores from disk"""
        try:
            if not self.vector_db_path.exists():
                return False
            
            # Load config of existing storage
            with open(self.vector_db_path / "config.json", 'r') as f:
                config = json.load(f)
            self.embedding_model_name = config.get('embedding_model', self.embedding_model_name)
            self.embedding_dim = config.get('embedding_dim', self.embedding_dim)

            # Load processed IDs for incremental tracking
            processed_ids_path = self.vector_db_path / "processed_ids.json"
            if processed_ids_path.exists():
                with open(processed_ids_path, 'r') as f:
                    self._processed_ids = set(json.load(f))
            else:
                self._processed_ids = set()
            
            # Load LangChain FAISS vector stores
            title_store_path = self.vector_db_path / "title_vector_store"
            ner_store_path = self.vector_db_path / "ner_vector_store"
            
            if title_store_path.exists():
                self.title_vector_store = FAISS.load_local(str(title_store_path), self.embedding_model, allow_dangerous_deserialization=True)
                # Set the index reference for compatibility
                self.title_index = self.title_vector_store.index
                
            if ner_store_path.exists():
                self.ner_vector_store = FAISS.load_local(str(ner_store_path), self.embedding_model, allow_dangerous_deserialization=True)
                # Set the index reference for compatibility
                self.ner_index = self.ner_vector_store.index

            vector_db_size = self._get_vector_db_size()
            print(f"✅ Loaded vector DB with {vector_db_size} vectors")
            return True
            
        except Exception as e:
            print(f"❌ Failed to load vector DB: {e}")
            return False
    
    # def search_by_title(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
    #     """Search recipes by title similarity (legacy method, returns dicts for backward compatibility)"""
    #     pydantic_results = self._search_by_title_pydantic(query, top_k)
    #     return [result.model_dump() for result in pydantic_results]
    
    # def search_by_ingredients(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
    #     """Search recipes by ingredient similarity (legacy method, returns dicts for backward compatibility)"""
    #     pydantic_results = self._search_by_ingredients_pydantic(query, top_k)
    #     return [result.model_dump() for result in pydantic_results]
    
    # def hybrid_search(self, query: str, alpha: float = 0.7) -> List[Dict[str, Any]]:
    #     """Hybrid search combining title and ingredient similarity (legacy method)"""
    #     pydantic_results = self._hybrid_search_pydantic(query, alpha)
    #     return [result.model_dump() for result in pydantic_results]

    def recommend_recipes(self, ingredients: List[str]) -> RAGResponse:
        """
        Recommend recipes based on provided ingredients using RAG.
        
        Args:
            ingredients: List of ingredients available to the user
            
        Returns:
            RAGResponse with recommended recipes and explanations
        """
        ingredients_query = ", ".join(ingredients)
        prompt = f"I have these ingredients: {ingredients_query}. What recipes can I make with them?"
        
        return self.ask_recipe_question(prompt, search_type="ingredients")
    
    def rag_cooking_instructions(self, title: str) -> RAGResponse:
        """
        Get detailed cooking instructions for a specific recipe using RAG.
        
        Args:
            title: Recipe title to get instructions for
            
        Returns:
            RAGResponse with detailed cooking instructions
        """
        prompt = f"How do I cook {title}? Please provide detailed step-by-step cooking instructions."

        return self.ask_recipe_question(prompt, search_type="title")

    def rag_required_ingredients(self, title: str) -> RAGResponse:
        """
        Get required ingredients for a specific recipe using RAG.
        
        Args:
            title: Recipe title to get ingredients for
            
        Returns:
            RAGResponse with required ingredients and quantities
        """
        prompt = f"What ingredients do I need to make {title}? Please list all required ingredients with quantities."
        
        return self.ask_recipe_question(prompt, search_type="title")

# Example usage
if __name__ == "__main__":
    print("=== RAG Recipe Assistant ===")
    
    # Initialize the assistant
    rag_assistant = RAGRecipeAssistant(
        embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        vector_db_path="recipe_vector_db",
        top_k=5,
        llm_model="gpt-4.1-nano",
        temperature=0.7
    )
    
    # # Try to load existing vector DB
    # if rag_assistant.load_vector_db():
    #     print("✅ Vector DB loaded successfully")
        
    # Example usage of the main functions
    try:
        # Recipe recommendation based on ingredients
        response = rag_assistant.recommend_recipes(["chicken", "tomatoes", "onions"])
        print(f"\n🔍 Recipe recommendations: {len(response.retrieved_recipes)} found")
    
        # Get cooking instructions for a specific recipe
        response = rag_assistant.rag_cooking_instructions("chicken curry")
        print(f"\n👨‍� Cooking instructions: {response.confidence_score:.1%} confidence")
    
        # Get required ingredients for a recipe
        response = rag_assistant.rag_required_ingredients("pasta")
        print(f"\n🛒 Required ingredients: {response.confidence_score:.1%} confidence")
    
    except Exception as e:
        print(f"⚠️ Error: {e}")
        print("Make sure OPENAI_API_KEY is set")
    # else:
    #     print("❌ No vector DB found. Please load data first:")
    #     print("df = pd.read_csv('dataset/full_dataset.csv')")
    #     print("rag_assistant.create_embeddings(df)")
