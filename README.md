# **Datasets**

## **English**
allenai/c4 (Common crawl data) for english tokens

## **Hindi (mothertongue)**
ai4bharat/sangrah for hindi tokens

## **Santali (Extremely Low resource language)**
- wiki dataset
- ltrc resources
- bpcc corpus
- translated data from indic trans 2 model (mt.ipynb has the source script)

Data deduplication and quality improvement script in san.ipynb (implemented minhash to deduplicate) 
around 140k deduplicated sentences for santali, translating even more for pretraining
 Total texts: 581,002
   Total size: 63,682,825 characters
   Estimated training tokens: ~21,227,608 (approximately 3 chars/token) [Oversampled 4 times]
   File size: 166.56 MB

Main issue with Santali datasets is that a lot of them are redundant and after starting with 500k sentences from the internet, deduplication brought it down to 97k
The tokenizer however was trained only on those 97k sentences which were from the internet 


## Tokenizer stats in vocab_analysis.txt
tokenizer.ipynb has training code for Sentence Piece (bpe) tokenizer. Byte fallback enabled, 650k (300k english 250k hindi 100k santali) sentences used in total to train this. 

**Compression ratioes :**
ENGLISH COVERAGE ANALYSIS
------------------------------
Token Coverage Rate: 1.0000 (100.00%)
Character Coverage Rate: 1.0000 (100.00%)
Average Compression: 4.47 chars/token

HINDI COVERAGE ANALYSIS
------------------------------
Token Coverage Rate: 1.0000 (100.00%)
Character Coverage Rate: 1.0000 (100.00%)
Average Compression: 4.04 chars/token

SANTALI COVERAGE ANALYSIS
------------------------------
Token Coverage Rate: 1.0000 (100.00%)
Character Coverage Rate: 1.0000 (100.00%)
Average Compression: 3.19 chars/token


# **Pre training**

Qwen 3 architecture can be recreated from its technical report. 
[Link to paper](https://arxiv.org/pdf/2505.09388)

The architecture of the Qwen3 dense models is similar to Qwen2.5 (Yang et al., 2024b), including using
Grouped Query Attention (GQA, Ainslie et al., 2023), SwiGLU (Dauphin et al., 2017), Rotary Positional
Embeddings (RoPE, Su et al., 2024), and RMSNorm (Jiang et al., 2023) with pre-normalization. Besides,
we remove QKV-bias used in Qwen2 (Yang et al., 2024a) and introduce QK-Norm (Dehghani et al., 2023)
to the attention mechanism to ensure stable training for Qwen3. 

An improvement from my side to this architecture was the use of Muon optimizer for dense linear layers to improve convergence speed.

136.9M parameters. Other model details in pretraining/qwen3_model
Training logs in training logs directory .txt files

# **Fine tuning**

I found that Using datasets like time dial which mask a token and then train model to predict it will not work well for a model this small. The best option was to use synthetic datasets which were created by LLMs for finetuning. [All synthetic datasets in synthetic_finetune_data]

For english semantic similarity, STS-B was used with categorizing target scores into 5 classes (very similar to very different)

Instruction fine tuning done so that the model does not learn to repeat the question, only learns to predict answer tokens.

Initially had a lot of padding being accounted in the loss resulting in a bias of the model towards smaller outputs. This was fixed and the model had a lot of performance increase for this task.

To preserve generality, starting few layers were freezed for finetuning.

## Tasks and performance

### Spatial and temporal reasoning
Trained model with yes/no questions. 

### Semantic similarity
Model has 5 options to choose from; very similar, similar, somewhat similar, different and very different.

This type of modelling makes this more of a classification task.

### PERPLEXITY EVALUATION
------------------------------
📊 Calculating perplexity for Baseline (Reasoning subset)...
  Baseline (Reasoning subset) perplexity: 1629571.43 (avg loss: 14.3038)
📊 Calculating perplexity for Reasoning Model...
  Reasoning Model perplexity: 1.51 (avg loss: 0.4092)
📊 Calculating perplexity for Baseline (Similarity subset)...
  Baseline (Similarity subset) perplexity: 84734.64 (avg loss: 11.3473)

### TASK ACCURACY EVALUATION
------------------------------

📋 Evaluating temporal_reasoning...
📋 Evaluating temporal_reasoning accuracy for Baseline...
  Baseline temporal_reasoning accuracy: 0.00% (0/100)
📋 Evaluating temporal_reasoning accuracy for ReasoningModel...
  ReasoningModel temporal_reasoning accuracy: 70.00% (70/100)
🔍 Performing error analysis for temporal_reasoning...

📋 Evaluating spatial_reasoning...
📋 Evaluating spatial_reasoning accuracy for Baseline...
  Baseline spatial_reasoning accuracy: 0.00% (0/100)
📋 Evaluating spatial_reasoning accuracy for ReasoningModel...
  ReasoningModel spatial_reasoning accuracy: 72.00% (72/100)
🔍 Performing error analysis for spatial_reasoning...

📊 Calculating perplexity for Baseline (Reasoning subset)...
  Baseline (Reasoning subset) perplexity: 1629571.43 (avg loss: 14.3038)
📊 Calculating perplexity for Baseline (Similarity subset)...
  Baseline (Similarity subset) perplexity: 84734.64 (avg loss: 11.3473)
📊 Calculating perplexity for Similarity Model...
  Similarity Model perplexity: 23538.07 (avg loss: 10.0664)

### TASK ACCURACY EVALUATION
------------------------------

📋 Evaluating hindi_semantic_similarity...
📋 Evaluating hindi_semantic_similarity accuracy for Baseline...
  Baseline hindi_semantic_similarity accuracy: 0.00% (0/100)
📋 Evaluating hindi_semantic_similarity accuracy for SimilarityModel...
  SimilarityModel hindi_semantic_similarity accuracy: 61.00% (61/100)
🔍 Performing error analysis for hindi_semantic_similarity...


📋 Evaluating english_semantic_similarity...
📋 Evaluating english_semantic_similarity accuracy for Baseline...
  Baseline english_semantic_similarity accuracy: 0.00% (0/100)
📋 Evaluating english_semantic_similarity accuracy for SimilarityModel...
  SimilarityModel english_semantic_similarity accuracy: 66.00% (66/100)
🔍 Performing error analysis for english_semantic_similarity...

The drastic imporvement in temporal and spatial reasoning is due to question answers being just yes and no.

For the semantic similarity task, the model has just learnt to classify everything with the same structure as the training data to be similar, and no further progress was observed here.

