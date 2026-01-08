# Qwen Model Pretraining on Homesense Company Document

This project demonstrates continued pretraining and supervised fine-tuning of a Qwen language model on the Homesense company document using Unsloth for efficient training.

## Overview

The notebook implements a two-stage training approach:
1. **Continued Pretraining (CPT)**: Adapts the base Qwen model to the Homesense company document domain
2. **Supervised Fine-Tuning (SFT)**: Fine-tunes the model for question-answering tasks using chat format

## Approaches Used

### 1. Continued Pretraining (CPT)
- **Purpose**: Domain adaptation by training the model on Homesense company documents
- **Method**: Unsupervised language modeling on company-specific text
- **Key Features**:
  - Uses `UnslothTrainer` with special configuration for continued pretraining
  - Includes embedding layers (`embed_tokens` and `lm_head`) in training
  - Uses separate learning rates for embeddings vs other parameters
  - Environment variable `UNSLOTH_RETURN_LOGITS=1` to disable CCE (not supported for CPT)

### 2. Supervised Fine-Tuning (SFT)
- **Purpose**: Enable question-answering capabilities using chat format
- **Method**: Instruction-following training on Alpaca dataset
- **Key Features**:
  - Uses Qwen chat template format (`<|im_start|>user/assistant<|im_end|>`)
  - Excludes embedding layers from training (standard SFT approach)
  - Merges CPT adapters into base model before creating new SFT adapters

### 3. Parameter-Efficient Fine-Tuning (PEFT)
- **Technique**: LoRA (Low-Rank Adaptation)
- **Configuration**:
  - Rank (r): 128
  - LoRA alpha: 32
  - LoRA dropout: 0 (optimized for Unsloth)
  - Rank Stabilized LoRA (rslora): Enabled
  - Target modules vary by stage:
    - **CPT**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `embed_tokens`, `lm_head`
    - **SFT**: `q_proj`, `k_proj`, `gate_proj`, `up_proj`, `down_proj` (no embeddings)

## Text Processing Techniques

### 1. Hierarchical Chunking Strategy
The document is processed using a three-level hierarchical approach:

- **Level 1: Paragraph Splitting**
  - Splits document by double newlines (`\n\n`)
  - Includes full paragraphs if they fit within token limit
  - Minimum paragraph tokens: 10

- **Level 2: Section Splitting**
  - Within long paragraphs, splits by single newlines (`\n`)
  - Includes full sections if they fit within token limit
  - Minimum section tokens: 5

- **Level 3: Sentence Splitting**
  - Within long sections, splits into individual sentences
  - Uses NLTK's `sent_tokenize` with regex fallback
  - Handles abbreviations (Dr., Mr., Inc., etc.)
  - Minimum sentence tokens: 5

### 2. Sentence Splitting Implementation
- **Primary Method**: NLTK's Punkt tokenizer
- **Fallback Method**: Regex-based splitting with abbreviation protection
- **Features**:
  - Protects common abbreviations from being split
  - Handles multiple sentence endings (`.`, `!`, `?`)
  - Robust error handling with graceful degradation

### 3. Token-Based Processing
- **Token Counting**: Uses model's tokenizer to count tokens accurately
- **Token-Based Truncation**: Respects token boundaries (avoids mid-word cuts)
- **Max Tokens per Chunk**: `MAX_SEQ_LENGTH - 50` (leaves room for EOS and padding)
- **Sequence Length**: 2048 tokens (with automatic RoPE scaling support)

### 4. Data Augmentation
- Combines original and rewritten versions of the Homesense document
- Increases training data diversity and coverage

### 5. Data Formatting
- **CPT Format**: Raw text chunks with EOS token appended
- **SFT Format**: Qwen chat template with user/assistant messages
- **EOS Token**: Added to all training examples to teach proper generation stopping

### 6. Duplicate Removal
- Removes duplicate chunks while preserving order
- Maintains metadata for each chunk (type, tokens, indices)

## Training Techniques

### 1. Optimizer
- **Type**: AdamW 8-bit (`adamw_8bit`)
- **Benefits**: Reduces memory usage while maintaining training quality

### 2. Learning Rate Configuration
- **CPT**:
  - Main learning rate: `5e-5`
  - Embedding learning rate: `5e-6` (10x smaller)
  - Rationale: Embeddings need slower updates for stable training
- **SFT**:
  - Learning rate: `2e-4` (higher for faster adaptation)
  - No separate embedding learning rate (embeddings not trained)

### 3. Learning Rate Scheduler
- **Type**: Cosine annealing
- **Warmup Ratio**: 0.1 (10% of training steps)
- **Benefits**: Smooth learning rate decay for better convergence

### 4. Gradient Management
- **Gradient Checkpointing**: `"unsloth"` (optimized version)
- **Gradient Accumulation**:
  - CPT: 8 steps
  - SFT: 4 steps
- **Benefits**: Enables larger effective batch sizes with limited GPU memory

### 5. Training Hyperparameters

#### Continued Pretraining:
- **Epochs**: 5
- **Batch Size**: 2 per device
- **Effective Batch Size**: 16 (2 × 8 gradient accumulation)
- **Weight Decay**: 0.00
- **Max Sequence Length**: 2048

#### Supervised Fine-Tuning:
- **Epochs**: 1
- **Batch Size**: 2 per device
- **Effective Batch Size**: 8 (2 × 4 gradient accumulation)
- **Weight Decay**: 0.01
- **Max Sequence Length**: 2048

### 6. Memory Optimization
- **4-bit Quantization**: Optional (disabled in default config)
- **Unsloth Optimizations**: Automatic padding-free training, optimized kernels
- **Gradient Checkpointing**: Reduces memory footprint for long sequences

### 7. Model Configuration
- **Base Model**: Qwen2.5-1.5B (can be changed to 0.5B, 3B, etc.)
- **Data Type**: Auto-detected (Float16 for T4/V100, BFloat16 for Ampere+)
- **RoPE Scaling**: Automatic support for any sequence length

## Model Architecture Details

### Base Model
- **Family**: Qwen2.5
- **Size**: 1.5B parameters (default)
- **Architecture**: Transformer-based with RoPE positional encoding

### LoRA Configuration
- **Rank**: 128 (controls adapter capacity)
- **Alpha**: 32 (scaling factor)
- **Dropout**: 0 (optimized for Unsloth)
- **Bias**: None (optimized setting)
- **RSLoRA**: Enabled (rank stabilized LoRA for better training stability)

## Data Pipeline

### Input Documents
- `homesense_company_document.txt`: Original company document
- `homesense_company_document_rewritten.txt`: Rewritten version for augmentation

### Processing Steps
1. Load and combine both documents
2. Split into hierarchical chunks (paragraphs → sections → sentences)
3. Filter by minimum token requirements
4. Remove duplicates
5. Add EOS tokens
6. Create HuggingFace Dataset

### Output Files
- `homesense_chunks.json`: Chunks with metadata
- `homesense_chunks_pairs.json`: Sequential pairs for analysis
- `test_results_*.json`: Inference test results

## Training Workflow

### Stage 1: Continued Pretraining
1. Load base Qwen model with Unsloth
2. Configure LoRA adapters (including embeddings)
3. Prepare document chunks
4. Train with `UnslothTrainer` (5 epochs)
5. Save LoRA adapters

### Stage 2: Supervised Fine-Tuning
1. Load continued pretraining model
2. Merge CPT adapters into base model
3. Create new LoRA adapters (excluding embeddings)
4. Load and format Alpaca dataset (2K samples)
5. Format using Qwen chat template
6. Train with `UnslothTrainer` (1 epoch)
7. Save final model

## Experimentation Journey and Challenges

This section documents the iterative experimentation process, challenges encountered, and lessons learned during model development.

### Phase 1: Initial Approach with Fixed Chunking
**Configuration:**
- Document splitting: Fixed-size chunks with overlapping windows
- CPT epochs: 2-3
- Model: Qwen2.5-1.5B
- Target modules: Standard LoRA modules (excluding embeddings)

**Results:**
- ❌ Model failed to learn factual information from documents
- ❌ Poor memorization of company-specific details
- ❌ Inability to recall facts even with context

**Analysis:**
- Fixed chunking with overlapping windows may have disrupted semantic coherence
- Insufficient training epochs for domain adaptation
- Chunk boundaries may not align with natural text boundaries

### Phase 2: Improved Hierarchical Chunking
**Configuration:**
- Document splitting: Hierarchical chunking (paragraphs → sections → sentences)
- CPT epochs: 2-3 (increased from Phase 1)
- SFT epochs: 1
- Model: Qwen2.5-1.5B
- Target modules: **Same target modules for both CPT and SFT** (including `embed_tokens` and `lm_head`)

**Results:**
- ✅ Improved fact recall when sentence start was provided as prompt
- ⚠️ Still significant hallucination issues
- ⚠️ Model learned question-answering behavior from Alpaca dataset
- ❌ Could not fully retrieve accurate information from company documents
- ❌ SFT training appeared to interfere with CPT-learned knowledge

**Analysis:**
- Hierarchical chunking improved semantic coherence
- Using same target modules for CPT and SFT may have caused knowledge interference
- Embedding layers trained in both stages could have overwritten domain-specific knowledge
- Need to separate CPT and SFT adapter training

### Phase 3: Overfitting Attempt
**Configuration:**
- CPT epochs: 5 (overfitting approach)
- SFT epochs: 1
- SFT samples: 2,000 from Alpaca dataset
- Model: Qwen2.5-1.5B
- Target modules: Same for both stages (including embeddings)

**Results:**
- ✅ Model learned question-answering behavior well
- ✅ Good chat format adherence
- ❌ Severe hallucination about document-specific facts
- ❌ Model generated plausible-sounding but incorrect information
- ❌ Overfitting did not improve factual accuracy

**Analysis:**
- Overfitting on CPT did not solve hallucination problem
- SFT training on general QA dataset may have diluted domain-specific knowledge
- Embedding layers trained in both stages likely caused knowledge conflict
- Need to preserve CPT knowledge during SFT

### Phase 4: Separated Target Modules
**Configuration:**
- CPT epochs: 5 (maintained overfitting)
- CPT target modules: Includes `embed_tokens` and `lm_head`
- SFT epochs: 1
- SFT samples: 2,000 from Alpaca
- SFT target modules: **Excludes `embed_tokens` and `lm_head`** (only attention and MLP layers)
- Model: Qwen2.5-1.5B

**Results:**
- ⚠️ Attempted to prevent SFT from overwriting CPT embeddings
- ❌ Still experiencing hallucination issues
- ❌ Responses not significantly improved
- ❌ Model still generates incorrect factual information

**Analysis:**
- Removing embedding layers from SFT target modules did not fully solve the problem
- Hallucination may stem from deeper architectural or training issues
- Possible causes:
  - Insufficient training data for domain knowledge
  - Model capacity limitations (1.5B may be too small)
  - Training dynamics between CPT and SFT stages
  - Need for better regularization or training strategies

### Key Challenges Identified

1. **Hallucination Problem**
   - Persistent issue across all phases
   - Model generates plausible but incorrect information
   - Not resolved by overfitting or module separation

2. **Knowledge Interference**
   - SFT training appears to interfere with CPT-learned knowledge
   - Even with separated target modules, knowledge retention is poor
   - May need different training strategies

3. **Factual Accuracy**
   - Model struggles to maintain factual accuracy from source documents
   - Better at learning patterns than specific facts
   - May require different training objectives or data formats

4. **Training Dynamics**
   - Relationship between CPT and SFT stages needs optimization
   - Current approach of sequential training may not be optimal
   - May need joint training or different fine-tuning strategies

### Lessons Learned

1. **Chunking Strategy Matters**
   - Hierarchical chunking (paragraphs → sections → sentences) performs better than fixed-size chunks
   - Preserves semantic coherence and natural boundaries
   - Token-based processing respects model's tokenization

2. **Target Module Selection**
   - Including embeddings in CPT helps domain adaptation
   - Excluding embeddings from SFT may help preserve CPT knowledge
   - However, this alone does not solve hallucination

3. **Training Epochs**
   - More epochs (5) help with pattern learning
   - But overfitting does not guarantee factual accuracy
   - Need balance between memorization and generalization

4. **Two-Stage Training Complexity**
   - Sequential CPT → SFT training has challenges
   - Knowledge transfer between stages is not straightforward
   - May need alternative approaches (e.g., joint training, different objectives)

### Current Status and Next Steps

**Current Configuration:**
- Hierarchical chunking strategy (proven effective)
- 5 epochs CPT with embedding layers
- 1 epoch SFT without embedding layers
- 2K Alpaca samples for QA behavior

**Remaining Issues:**
- Hallucination in factual responses
- Inability to accurately retrieve document-specific information
- Knowledge interference between training stages

**Why These Issues Occur (Community Insights):**
The challenges encountered align with **expected behavior** based on community consensus:
- CPT trains language modeling (next token prediction), not knowledge storage
- Using general QA datasets (Alpaca) doesn't teach domain-specific facts
- Sequential CPT → SFT can cause knowledge interference
- LLMs learn statistical patterns, not discrete facts like databases

**Potential Solutions to Explore (Community-Validated):**
1. **✅ Generate QA Pairs from Documents**: Create question-answer pairs directly from Homesense documents (not general datasets)
2. **✅ Domain-Specific SFT**: Train SFT on Homesense QA pairs instead of Alpaca
3. **✅ RAG Approach**: Consider retrieval-augmented generation for exact recall
4. **✅ Light CPT**: Use 1-2 epochs CPT only for vocabulary/style alignment
5. **Model Size**: Try larger models (3B+) for better capacity
6. **Hybrid Approach**: Combine light CPT (vocabulary) + SFT (domain QA) + RAG (retrieval)

**See "Community Insights and Best Practices" section below for detailed explanations and recommended pipeline.**

## Inference

### Text Generation
- Uses token-based prompt extraction
- Temperature: 0.3-0.7 (lower for more deterministic outputs)
- Max new tokens: 200-500
- Streaming support with `TextIteratorStreamer`

### Chat Interface
- Formats prompts using Qwen chat template
- Extracts assistant responses automatically
- Handles multi-turn conversations

## Evaluation

### Memorization Testing
- Tests model's ability to continue from training sample prompts
- Uses token-based truncation (first N tokens)
- Compares generated text with expected continuations
- Saves results to JSON for analysis

## Dependencies

### Core Libraries
- `unsloth`: Fast language model training framework
- `transformers`: HuggingFace transformers library (v4.56.2)
- `peft`: Parameter-efficient fine-tuning
- `trl`: Transformer Reinforcement Learning (v0.22.2)
- `datasets`: HuggingFace datasets (v4.3.0)

### Optimization Libraries
- `bitsandbytes`: 8-bit optimizers
- `accelerate`: Training acceleration
- `xformers`: Efficient attention mechanisms
- `triton`: GPU kernel compilation

### Text Processing
- `nltk`: Natural language toolkit (optional, with fallback)
- `sentencepiece`: Tokenization
- `protobuf`: Data serialization

## Key Features

1. **Efficient Training**: Unsloth provides 2x faster training with optimized kernels
2. **Memory Efficient**: Gradient checkpointing, 8-bit optimizers, optional 4-bit quantization
3. **Flexible Chunking**: Hierarchical approach handles documents of any size
4. **Robust Processing**: Multiple fallback mechanisms for sentence splitting
5. **Two-Stage Training**: Domain adaptation followed by task-specific fine-tuning
6. **Chat Format Support**: Native Qwen chat template integration

## Model Saving

### LoRA Adapters
- Saved separately from base model
- Can be merged: `model.merge_and_unload()`
- Smaller file size, easy to share

### Merged Model
- Full model with adapters merged
- Larger file size but easier to deploy
- Can be saved after merging

## Notes and Tips

### Training Configuration

1. **GPU Memory**: If running out of memory, reduce:
   - `per_device_train_batch_size` (try 1)
   - `MAX_SEQ_LENGTH` (try 1024)
   - Disable gradient checkpointing (not recommended)

2. **Training Time**: Depends on:
   - GPU type (T4 vs A100)
   - Number of epochs
   - Model size
   - Dataset size

3. **Model Options**: Available models:
   - `Qwen/Qwen2.5-0.5B`: Smallest, fastest
   - `Qwen/Qwen2.5-1.5B`: Balanced (default)
   - `Qwen/Qwen2.5-3B`: Better quality, more memory

### Best Practices from Experimentation

4. **Chunking Strategy**:
   - ✅ Use hierarchical chunking (paragraphs → sections → sentences)
   - ❌ Avoid fixed-size chunks with overlapping windows
   - ✅ Preserve semantic boundaries and natural text structure
   - ✅ Use token-based processing to respect model tokenization

5. **Target Module Selection**:
   - ✅ Include `embed_tokens` and `lm_head` in CPT for domain adaptation
   - ✅ Exclude `embed_tokens` and `lm_head` from SFT to preserve CPT knowledge
   - ⚠️ This helps but may not fully solve knowledge interference issues

6. **Training Epochs**:
   - ✅ 5 epochs for CPT helps with pattern learning
   - ⚠️ Overfitting does not guarantee factual accuracy
   - ⚠️ More epochs may improve memorization but not necessarily reduce hallucination

7. **Hallucination Mitigation** (Current Challenges):
   - ⚠️ Model may hallucinate even after extensive training
   - ⚠️ Separating target modules helps but doesn't fully solve the issue
   - 💡 Consider creating QA pairs directly from documents instead of general datasets
   - 💡 Explore larger models (3B+) for better capacity
   - 💡 Consider retrieval-augmented generation (RAG) as alternative approach

8. **Two-Stage Training**:
   - ⚠️ Sequential CPT → SFT can cause knowledge interference
   - ⚠️ SFT on general QA datasets may dilute domain-specific knowledge
   - 💡 Consider joint training or curriculum learning approaches
   - 💡 Create domain-specific QA pairs from source documents

## Environment Setup

### Required Environment Variables
- `UNSLOTH_RETURN_LOGITS=1`: For continued pretraining (disables CCE)
- Remove/clear for SFT training

### Platform Support
- Tested on Google Colab (T4, A100)
- Works on local GPUs with CUDA support
- Automatic dtype detection based on GPU architecture

## Community Insights and Best Practices

This section consolidates community-validated insights from Hugging Face forums, Reddit (r/LocalLLaMA), GitHub issues, Unsloth discussions, and production practice. These insights explain why certain approaches work or fail, and what the community has learned through extensive experimentation.

### Core Misunderstanding: Training ≠ Knowledge Storage

**⚠️ Critical Insight**: Training an LLM on raw documents does **NOT** teach it the knowledge in those documents.

#### What Continued Pretraining (CPT) Actually Does

✅ **What CPT Achieves:**
- Teaches the model to generate text in the style, vocabulary, and distribution of your documents
- Improves fluency on domain-specific language
- Slightly biases attention toward your terminology
- Aligns the model's output distribution with your domain

❌ **What CPT Does NOT Do:**
- It does **not** reliably make the model answer questions about the document
- It does **not** create stable factual recall
- It does **not** behave like a human "who read the document"
- It does **not** store facts like a database

**Community Consensus**: This is repeated constantly across Hugging Face forums and Reddit discussions. LLMs learn statistical correlations in weights, not discrete facts.

### Why "Memorization" Through CPT Fails

**The Fundamental Problem:**
- LLMs store **statistical correlations** in weights, not facts like a database
- When you CPT on raw text, the model learns **what usually comes next**, not **why** or **how to answer questions**
- This is why:
  - Beginning of chunks works better than middle (autoregressive bias)
  - Completion looks good but QA fails (no question supervision)
  - Hallucinations increase after heavy CPT (overfitting to patterns, not facts)
  - Overtraining worsens factual reliability (destroys generalization)

**This is expected behavior, not a bug.** The model is working as designed for language modeling, not knowledge storage.

### CPT vs SFT vs RAG: What Each Is Good For

#### 🔹 Continued Pretraining (CPT)

**Use CPT when:**
- ✅ You want domain vocabulary alignment
- ✅ You want better grammar/style for your domain
- ✅ You have millions of tokens of domain text
- ✅ You need the model to "sound like" your domain

**Do NOT use CPT for:**
- ❌ Question answering
- ❌ Knowledge recall
- ❌ Document understanding
- ❌ Factual accuracy

**Community Summary**: `CPT = "write like this domain"`

#### 🔹 Supervised Fine-Tuning (SFT / QA)

**Use SFT when:**
- ✅ You want the model to answer questions
- ✅ You want factual correctness
- ✅ You want instruction following
- ✅ You have structured QA pairs (even just a few thousand)

**Advantages:**
- Works with only a few thousand high-quality QA pairs
- Even smaller models (1-3B) can perform well
- Provides clear supervision signal
- Reduces hallucination compared to CPT

**Community Summary**: `SFT = "answer like this"`

#### 🔹 Retrieval-Augmented Generation (RAG)

**Use RAG when:**
- ✅ You want exact recall
- ✅ You want updates without retraining
- ✅ You care about correctness above all
- ✅ You have long documents or frequently changing information

**Advantages:**
- Grounds responses in actual source material
- Can update knowledge without retraining
- Provides citations and traceability
- Best for production systems requiring accuracy

**Community Summary**: `RAG = "look it up, then answer"`

**📌 Community Conclusion**: If accuracy matters → **RAG beats training every time.**

### Why Duplicating Text or Increasing Epochs Doesn't Help

**Community Agreement:**
- ❌ Duplicating text ≈ increasing epochs
- ❌ Both increase overfitting
- ❌ Neither improves reasoning or recall

**Effects of Over-Training:**
- Model becomes repetitive
- Hallucinations increase
- Middle-chunk recall gets worse
- QA performance degrades
- Overtraining does not create knowledge — it destroys generalization

**Key Insight**: Knowledge emerges from **scale + diversity + structure**, not from memorizing documents. Base models like GPT/LLaMA "know everything" because they were trained on:
- Trillions of tokens
- Massive diversity
- Strong instruction tuning
- RLHF alignment
- Years of compute

You cannot replicate this with 30 pages, CPT only, or small models.

### Why Start-of-Chunk Prompts Work Better

This is well-known and expected behavior. Reasons include:

1. **Autoregressive Bias**: Models are trained to predict next tokens, so they're better at continuing from beginnings
2. **Context Window Decay**: Attention to middle/end of sequences degrades
3. **Chunk Boundary Effects**: Natural boundaries at chunk starts provide better context
4. **No Question Supervision**: Without explicit QA training, the model defaults to completion behavior

**What This Means**: CPT trains "next token prediction", not "content understanding". This is why structured QA pairs are essential for factual recall.

### Target Modules: Community Best Practices

**Most Common for QA SFT:**
```python
["q_proj", "k_proj", "v_proj", "o_proj"]
```

**Larger Datasets / Higher Capacity:**
```python
["q_proj", "k_proj", "v_proj", "o_proj",
 "gate_proj", "up_proj", "down_proj"]
```

**Minimal (Small Data):**
```python
["q_proj", "v_proj"]
```

**⚠️ Including `embed_tokens` or `lm_head`:**
- Rarely needed for QA tasks
- Increases instability
- Often hurts QA accuracy
- Only use for CPT when you specifically need vocabulary alignment

**Community Recommendation**: For QA/SFT, stick to attention and MLP layers. Only include embeddings for CPT when vocabulary alignment is the goal.

### EOS Token & Formatting: Community Best Practice

**Always Include EOS Token:**
- Without EOS: Loss becomes unstable, model keeps generating, QA quality drops
- EOS teaches the model when to stop generating
- Critical for proper training signal

**Always Use Instruction Format for QA:**
- ❌ Raw text → Poor results
- ✅ Instruction + question + answer → Good results
- Format: `"Below is an instruction...\n\n### Instruction:\n{question}\n\n### Response:\n{answer}"`
- Or use chat templates: `<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>`

### Why Unsloth Isn't the Problem

**Community View**: Unsloth is fine. The approach is wrong.

**Unsloth:**
- ✅ Is fast and memory efficient
- ✅ Correctly implements LoRA/CPT/SFT
- ✅ Provides good training infrastructure

**But:**
- ❌ It cannot turn language modeling into knowledge reasoning
- ❌ HF Trainer ≈ Unsloth in outcome (same results)
- ❌ No accuracy benefit from switching tools

**The Real Issue**: The fundamental limitation is that language modeling (CPT) doesn't create knowledge storage. This is not a tool problem—it's an approach problem.

### What Actually Works: Community-Approved Pipeline

**✅ Best-Practice Pipeline:**

1. **Chunk Documents**
   - Semantic chunks (300-700 tokens)
   - Preserve meaning boundaries
   - Avoid arbitrary splits

2. **Generate QA Pairs**
   - Manual or synthetic generation
   - "Why / How / What if" questions
   - Not copy-paste from documents
   - Create diverse question types

3. **SFT on QA Pairs**
   - Instruction format
   - Few thousand samples is enough
   - Quality > quantity
   - Focus on factual accuracy

4. **Optional CPT (Light)**
   - 1-2 epochs max
   - Vocabulary alignment only
   - Not for knowledge memorization
   - Can help with domain fluency

5. **RAG for Exact Recall**
   - Especially for long documents
   - Best for production systems
   - Provides citations
   - Can update without retraining

### Final Community Verdict

**❌ Training on raw documents to "memorize" them does not work**

**✅ QA-structured SFT works**

**✅ RAG works best for accuracy**

**⚠️ CPT is auxiliary, not a solution**

**🧠 One-Line Summary**: 
> LLMs don't learn knowledge by reading documents — they learn behavior from structured supervision.

### Implications for This Project

Based on community insights, the challenges encountered in this project align with expected behavior:

1. **Hallucination Issues**: Expected when using CPT for knowledge memorization
2. **Better Start-of-Chunk Performance**: Normal autoregressive behavior
3. **QA Behavior vs. Factual Accuracy**: SFT teaches QA format, but without domain-specific QA pairs, factual accuracy suffers
4. **Knowledge Interference**: CPT and SFT serve different purposes; sequential training can conflict

**Recommended Next Steps:**
1. Generate QA pairs directly from Homesense documents
2. Train SFT on domain-specific QA pairs (not general Alpaca)
3. Consider RAG for production deployment
4. Use CPT only for vocabulary/style alignment (1-2 epochs max)

## Future Enhancements

### Immediate Improvements
1. **QA Pair Generation**: Develop strategy to generate high-quality QA pairs from Homesense documents
2. **Domain-Specific SFT**: Replace general Alpaca dataset with Homesense-specific QA pairs
3. **Evaluation Metrics**: Develop metrics to measure factual accuracy vs. hallucination

### Alternative Approaches
1. **RAG Implementation**: Consider retrieval-augmented generation for exact recall
2. **Hybrid Approach**: Combine light CPT (vocabulary) + SFT (QA) + RAG (retrieval)
3. **Larger Models**: Experiment with 3B+ models for better capacity

### Research Directions
1. **Joint Training**: Explore curriculum learning or joint CPT+SFT training
2. **Contrastive Learning**: Investigate techniques to reduce hallucination
3. **Fact-Checking Objectives**: Add objectives that penalize hallucination during training

