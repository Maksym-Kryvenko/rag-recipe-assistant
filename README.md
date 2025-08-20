# Basic Retrieval

Utilities for performing simple recipe lookups on a CSV dataset using Pandas. The core logic lives in `basic_retrieval.py` and exposes two helper functions:

1. `find_recipes_by_ingredient(ingredient_name, dataset) -> list[str]`
2. `get_recipe_details(recipe_title, dataset) -> dict`

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment variables (create .env file or export)
export OPENAI_API_KEY="sk-your-api-key-here"  # Required for RAG features
export LANGCHAIN_API_KEY="ls-your-api-key-here"  # Optional, for LangSmith tracing

# Run interactive demo
python rag_demo.py

# Or use basic retrieval
python basic_retrieval.py
```

---

# 🚀 RAG Recipe Assistant (Production Ready)

Advanced LangChain-powered Retrieval Augmented Generation system combining vector search with large language models. This is the **production-ready** solution providing intelligent recipe assistance with full observability.

## Key Features

- **🧠 LangChain Integration**: Structured prompts, chains, and memory
- **📊 LangSmith Tracing**: Complete observability and debugging
- **🔒 Pydantic Models**: Type safety and data validation
- **🗄️ Vector Search**: Semantic similarity using FAISS
- **🔄 Database Agnostic**: Migrate to Pinecone/PostgreSQL/ChromaDB
- **🎯 Multi-modal Search**: Title, ingredient, and hybrid search
- **📈 Confidence Scoring**: Quality assessment for all responses

## Architecture

```
User Question → Vector Search → Context Retrieval → LLM Generation → Structured Response
      ↓              ↓               ↓                 ↓              ↓
  [Embedding]    [FAISS Index]   [Top-K Recipes]   [GPT-4/3.5]   [Pydantic Model]
      ↓              ↓               ↓                 ↓              ↓
[all-MiniLM-L6-v2] [Similarity]  [Metadata]     [Prompt Template] [Validation]
```

## Usage Examples

### Basic RAG Query

```python
from rag_recipe_assistant import RAGRecipeAssistant
import pandas as pd

# Initialize with production settings
rag_assistant = RAGRecipeAssistant(
    embedding_model="all-MiniLM-L6-v2",  # Fast, efficient embeddings
    llm_model="gpt-3.5-turbo",           # Or "gpt-4" for better quality
    temperature=0.7,                     # Balanced creativity
    top_k=3                              # Retrieve top 3 similar recipes
)

# Load dataset and create embeddings (one-time setup)
df = pd.read_csv('dataset/full_dataset.csv')
rag_assistant.create_embeddings(df)

# Ask natural language questions
response = rag_assistant.ask_recipe_question(
    "How do I make a delicious chicken curry with coconut milk?"
)

# Get structured response
print(f"🤖 Answer: {response.generated_response}")
print(f"📊 Confidence: {response.confidence_score:.1%}")
print(f"📚 Sources: {', '.join(response.sources_used)}")
print(f"💭 Reasoning: {response.reasoning}")

# Access retrieved recipes
for recipe in response.retrieved_recipes:
    print(f"   📖 {recipe.title} (similarity: {recipe.similarity_score:.3f})")
```

### Advanced Features

```python
# Multiple search strategies
title_results = rag_assistant._search_by_title_pydantic("chicken curry", top_k=5)
ingredient_results = rag_assistant._search_by_ingredients_pydantic("coconut milk", top_k=5)
hybrid_results = rag_assistant._hybrid_search_pydantic("spicy curry")

# Production database migration
from production_migration_guide import VectorDBMigrator

migrator = VectorDBMigrator()
# Export to Pinecone
migrator.export_to_pinecone(rag_assistant.vector_records, "recipe-index")
# Export to PostgreSQL
migrator.export_to_postgresql(rag_assistant.vector_records, connection_string)
```

### Response Model Structure

```python
# All responses use Pydantic models for type safety
class RAGResponse(BaseModel):
    generated_response: str           # AI-generated answer
    confidence_score: float          # Quality assessment (0.0-1.0)
    reasoning: str                   # Explanation of confidence
    retrieved_recipes: List[SearchResult]  # Source recipes used
    sources_used: List[str]          # Recipe titles referenced
    search_metadata: Dict[str, Any]  # Additional context
```

---

# 📊 LangSmith Observability

Every RAG interaction is automatically traced in LangSmith for:

- **Performance Monitoring**: Track latency, token usage, costs
- **Quality Assessment**: Evaluate response quality and relevance
- **Debugging**: Inspect retrieval results and prompt performance
- **A/B Testing**: Compare different models and strategies

View traces at: https://smith.langchain.com/

---

## Dataset Requirements

Your dataframe (e.g. loaded from `full_dataset.csv`) must contain at least the following columns:

- `title`: Recipe title
- `ingredients`: (text / list serialized as string) ingredients list
- `directions`: (text / list serialized as string) preparation steps
- `NER`: A string containing named entities / ingredients extracted (used for ingredient search)

The ingredient lookup searches inside the `NER` column (case‑insensitive, substring match) and returns distinct recipe titles.

## Function Summaries

### find_recipes_by_ingredient
Input: an ingredient name (substring) and the dataframe.  
Output: list of recipe titles containing that ingredient (deduplicated).  
If nothing matches, a single‑element list with a "No recipes found..." message is returned (so you can safely iterate over results without extra conditionals).

### get_recipe_details
Input: a recipe title (substring match) and the dataframe.  
Output: dict with keys `ingredients`, `directions`, `NER` for the first matching row.  
If not found, returns `{"warning": "Recipe not found"}`.

## Quick Start

```python
import pandas as pd
from basic_retrieval import find_recipes_by_ingredient, get_recipe_details

# Load CSV (adjust path as needed)
df = pd.read_csv('dataset/full_dataset.csv')

# 1. Find recipes containing "tomato"
recipes = find_recipes_by_ingredient('tomato', df)
print(recipes[:5])  # show first 5 matches

# 2. Get details for a (partial) title
if recipes:
	details = get_recipe_details(recipes[0], df)
	print(details['ingredients'])
	print(details['directions'])
```

## Example Outputs

Ingredient search:
```python
find_recipes_by_ingredient('cream cheese', df)
# ['Creamy Corn', 'Taco Salad Chip Dip', 'Pear-Lime Salad', 'Taco Dip', ... ]
```

Ingredient search (no matches):
```python
find_recipes_by_ingredient('dragonfruit', df)
# ['No recipes found with ingredient \'dragonfruit\'']
```

Recipe details:
```python
get_recipe_details('Some Missing Title', df)
# {'ingredients': '["2 pkg. cream cheese", "2 c. shredded Cheddar cheese (8 oz.)", ... ]',
#  'directions': '["Combine softened cream and Cheddar cheeses.", "Add chopped up items.", ... ]',
#  'NER': '["cream cheese", "Cheddar cheese", "pimento", ... ]'
```

Recipe details (not found):
```python
get_recipe_details('Some Missing Title', df)
# {'warning': 'Recipe not found'}
```

## Behavior & Notes

- Searches are case‑insensitive.
- Ingredient search is substring based: searching for `nut` will match recipes whose `NER` includes `peanut`, `nutmeg`, etc.
- Whole-word search can be enabled to reduce false positives.
- Duplicate titles are removed before returning.
- `get_recipe_details` returns only the first match if multiple titles contain the substring provided.
- Returned values are raw strings from the CSV; you may need to parse them (e.g., if ingredients are JSON‑like strings).

---
---
# Prompt Engineering with LLM

Advanced recipe assistance using Large Language Models without RAG (Retrieval Augmented Generation). The core logic lives in `llm_recipe_assistant.py` and provides AI-powered recipe generation based on training knowledge.

## LLM Choice & Setup

**Selected: OpenAI GPT-4 API**
- **Reasoning**: Excellent instruction following, consistent structured output, reliable JSON generation
- **Setup**: Requires `OPENAI_API_KEY` environment variable

```bash
# Set API key (choose one method)
export OPENAI_API_KEY="sk-proj-your-key-here"  # Terminal session
echo "OPENAI_API_KEY=sk-proj-..." > .env  # Project-specific (recommended)
```

## Core Functions

1. `cooking_instructions(title: str) -> Dict[str, Any]`
2. `required_ingredients(title: str) -> Dict[str, Any]`

Both use Pydantic models for structured output validation and LangChain for prompt templating.

## Prompt Design Decisions

### 1. Role Definition
```
"You are an expert chef and cookbook author with 20+ years of experience."
```
**Why**: Establishes authority and expertise context for more realistic outputs.

### 2. Task Specificity  
Clear, single-purpose instructions rather than vague requests:
- "Generate step-by-step cooking instructions"
- "List ingredients required for this recipe"

### 3. Structured Output Format
Uses JSON schema with predefined fields:
```json
{
  "title": "Recipe name",
  "prep_time": "15 minutes",
  "cook_time": "25 minutes", 
  "servings": "4-6 people",
  "instructions": "Step-by-step guide...",
  "tips": "Professional cooking tips..."
}
```

### 4. Few-Shot Examples
Includes complete example outputs to demonstrate:
- Desired formatting style
- Level of detail expected
- Professional terminology usage

### 5. Constraints & Guidelines
- Realistic timing estimates
- Clear, actionable steps
- Safety considerations
- Professional cooking techniques

## Quick Start

```python
from llm_recipe_assistant import LLMRecipeAssistant

# Initialize (loads OPENAI_API_KEY from environment)
assistant = LLMRecipeAssistant()

# Get cooking instructions
instructions = assistant.cooking_instructions("Thai Green Curry")
print(instructions['instructions'])

# Get ingredient list  
ingredients = assistant.required_ingredients("Chocolate Chip Cookies")
print(ingredients['ingredients'])
```

## Example Outputs

### Input: "Marinated Flank Steak Recipe"

**Raw LLM Output (cooking_instructions):**
```json
{
  "title": "Marinated Flank Steak",
  "prep_time": "15 minutes (plus 2-8 hours marinating)",
  "cook_time": "10-12 minutes", 
  "servings": "4-6 people",
  "instructions": "1. Prepare marinade by whisking together olive oil, soy sauce, garlic, and herbs in a bowl.\n2. Place flank steak in a resealable bag and pour marinade over it. Marinate 2-8 hours.\n3. Remove steak from refrigerator 30 minutes before cooking to bring to room temperature.\n4. Preheat grill or grill pan to high heat (450-500°F).\n5. Remove steak from marinade and pat dry. Season with salt and pepper.\n6. Grill steak 4-6 minutes per side for medium-rare, or until desired doneness.\n7. Let steak rest for 5 minutes, then slice against the grain at a 45-degree angle.\n8. Serve immediately with your choice of sides.",
  "tips": "1. Slicing against the grain is crucial for tender flank steak\n2. Use a meat thermometer: 130°F for medium-rare, 140°F for medium\n3. Don't overcook - flank steak gets tough when cooked past medium"
}
```

**Raw LLM Output (required_ingredients):**
```json
{
  "title": "Marinated Flank Steak",
  "servings": "4-6 people",
  "ingredients": [
    "2 lbs flank steak",
    "1/3 cup olive oil",
    "1/4 cup soy sauce",
    "3 cloves garlic, minced",
    "2 tbsp fresh herbs (rosemary, thyme)",
    "1 tsp black pepper",
    "1/2 tsp salt"
  ],
  "optional_ingredients": [
    "1 tbsp honey (for sweetness)",
    "1 tsp red pepper flakes (for heat)",
    "2 tbsp balsamic vinegar (for tang)"
  ]
}
```

### Input: "Chocolate Chip Cookies" 

**Raw LLM Output (ingredients):**
```json
{
  "title": "Classic Chocolate Chip Cookies",
  "servings": "24 cookies",
  "ingredients": [
    "2 1/4 cups all-purpose flour",
    "1 tsp baking soda", 
    "1 tsp salt",
    "1 cup butter, softened",
    "3/4 cup granulated sugar",
    "3/4 cup brown sugar, packed",
    "2 large eggs",
    "2 tsp vanilla extract",
    "2 cups chocolate chips"
  ],
  "optional_ingredients": [
    "1 cup chopped walnuts",
    "1/2 tsp cinnamon",
    "1 tbsp instant coffee (enhances chocolate flavor)"
  ]
}
```

## Error Handling & Limitations

**Common Issues:**
- Hallucinated ingredients or techniques
- Cultural/regional recipe variations

**Error Responses:**
```python
# API failure
{"error": "API call failed: rate limit exceeded"}

# Invalid JSON from LLM  
{"error": "Failed to parse LLM response as JSON", "raw_response": "..."}

# Missing environment variable
ValueError: "OpenAI API key not found. Either set OPENAI_API_KEY..."
```

## Prompt Engineering Insights

### What Works Well:
1. **Explicit JSON schema** - reduces formatting errors
2. **Professional persona** - improves recipe authenticity  
3. **Concrete examples** - guides output style
4. **Specific constraints** - prevents unrealistic suggestions

### Challenges:
1. **Recipe variations** - LLM may suggest different regional styles
2. **Ingredient measurements** - Sometimes imprecise quantities  
3. **Equipment assumptions** - May assume tools not everyone has
4. **Dietary restrictions** - Doesn't automatically account for allergies/preferences

## Dependencies

```bash
pip install openai langchain-openai pydantic python-dotenv
```
---
# EMBEDDING MODEL EVALUATION
📊 Results:
Best model for current task: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2