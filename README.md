# JOI - Crisis-Aware AI Therapy Chatbot

> **DS-UA-301 Advanced Topics in Data Science - Capstone Project**

A sophisticated mental health support chatbot that combines custom-trained DistilBERT classifiers with GPT-4o to deliver empathetic, context-aware responses while maintaining robust crisis detection and intervention capabilities.

## Overview

JOI (Just One Interaction) is designed to provide immediate, empathetic support for individuals seeking mental health assistance. The system employs a two-layer architecture that first analyzes user input through multiple specialized classifiers before generating appropriate therapeutic responses.

### Key Capabilities

- **Emotion Recognition**: Identifies 32 distinct emotional states
- **Intent Classification**: Distinguishes between venting, advice-seeking, and neutral conversation
- **Crisis Detection**: Real-time risk assessment with three-tier classification
- **Empathetic Response Generation**: Context-aware, therapeutically-informed replies
- **Safety Monitoring**: 3-strike intervention system with resource provision

## System Architecture

### Two-Layer Design

```
User Input
    ↓
┌─────────────────────────────────────┐
│   CLASSIFIER LAYER (DistilBERT)    │
├─────────────────────────────────────┤
│  • Emotion Classifier (32 classes) │
│  • Intent Classifier (3 classes)   │
│  • Risk Classifier (3 levels)      │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│    GENERATOR LAYER (GPT-4o)         │
├─────────────────────────────────────┤
│  • Context-aware prompting          │
│  • Empathetic response generation   │
│  • Crisis intervention protocols    │
└─────────────────────────────────────┘
    ↓
Response + Safety Actions
```

### Classifier Specifications

1. **Emotion Classifier**
   - Base Model: `distilbert-base-uncased`
   - Classes: 32 emotions from EmpatheticDialogues dataset
   - Training: Fine-tuned on 76,488 utterances
   - Purpose: Understand emotional context for appropriate responses

2. **Intent Classifier**
   - Base Model: `distilbert-base-uncased`
   - Classes: Vent, Seek Advice, Neutral
   - Purpose: Determine if user wants to express feelings or receive guidance

3. **Risk Classifier**
   - Base Model: `distilbert-base-uncased`
   - Levels: Safe, Vague Ideation, Explicit Harm
   - Purpose: Detect crisis situations requiring intervention

## Dataset

### EmpatheticDialogues

- **Source**: Facebook AI Research (FAIR)
- **Size**: 76,488 training utterances, 6,313 validation utterances
- **Emotions**: 32 distinct categories including joy, sadness, anxiety, anger, fear, etc.
- **Structure**: Conversational pairs with emotional context labels

### Custom Crisis Dataset

A manually curated dataset for risk classification:
- **Safe**: General conversation, positive expressions
- **Vague Ideation**: Mentions of hopelessness, passive suicidal ideation
- **Explicit Harm**: Direct statements of self-harm intent or plans

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- OpenAI API key

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd joi-chatbot

# Install dependencies
pip install datasets transformers torch pandas matplotlib seaborn openai scikit-learn

# Set OpenAI API key
export OPENAI_API_KEY='your-api-key-here'
```

### Download and Extract Dataset

```python
# The notebook handles this automatically:
wget https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz
tar -xzf empatheticdialogues.tar.gz
```

## Usage

### Running the Notebook

1. **Train Classifiers** (Sections 3-5)
   - Emotion classifier training
   - Intent classifier training
   - Risk classifier training

2. **Test Individual Components** (Sections 6-8)
   - Evaluate each classifier independently
   - Review classification reports and metrics

3. **Launch Interactive Chat** (Section 9)
   ```python
   # Initialize and run the chatbot
   main()
   ```

### Interactive Commands

- Type your message to chat with JOI
- Type `quit` to end the conversation
- Use `reset_memory()` to clear conversation history

### Example Conversation

```
You: I'm feeling really anxious about my exam tomorrow

JOI: I can hear that you're feeling anxious about your exam. 
That's completely understandable - exams can bring up a lot of 
stress. What specifically is worrying you most about it?

You: I just feel like I'm going to fail

JOI: That fear of failure can be really overwhelming. Have you 
been able to prepare, or has the anxiety been getting in the way 
of studying?
```

## Safety Features

### Crisis Intervention Protocol

**3-Strike System**:
- Strike 1: Gentle check-in and resource mention
- Strike 2: Direct concern expression with resources
- Strike 3: Immediate crisis intervention message with emergency contacts

**Crisis Resources Provided**:
- 988 - Suicide & Crisis Lifeline (24/7)
- Crisis Text Line - Text HOME to 741741
- 911 for immediate danger

### Safety Mechanisms

1. **Real-time Risk Assessment**: Every message analyzed for crisis indicators
2. **Graduated Response**: Intervention intensity scales with risk level
3. **Resource Availability**: Crisis resources provided at appropriate thresholds
4. **Conversation Logging**: All sessions saved for review and analysis

## Model Performance

### Emotion Classifier
- **Architecture**: DistilBERT with 32-class classification head
- **Training**: 3 epochs with learning rate 2e-5
- **Dataset**: 76,488 training examples

### Intent Classifier
- **Architecture**: DistilBERT with 3-class classification head
- **Training**: 3 epochs with learning rate 2e-5
- **Dataset**: Custom labeled subset of EmpatheticDialogues

### Risk Classifier
- **Architecture**: DistilBERT with 3-class classification head
- **Training**: 5 epochs with learning rate 2e-5
- **Dataset**: Custom crisis-focused dataset

## Technical Implementation

### Key Technologies

- **PyTorch**: Deep learning framework
- **Transformers (Hugging Face)**: Model architecture and training
- **OpenAI GPT-4o**: Response generation
- **DistilBERT**: Efficient classification models
- **Scikit-learn**: Evaluation metrics

### Training Configuration

```python
TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    learning_rate=2e-5,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)
```

### Context Management

- Maintains conversation history
- Integrates classification results into GPT-4o prompts
- Preserves emotional context across turns
- Tracks crisis indicators across conversation

## Project Structure

```
JOI_COMPLETE.ipynb
├── Part 1: Setup & Dependencies
├── Part 2: Load EmpatheticDialogues Dataset
├── Part 3: Train Emotion Classifier
├── Part 4: Train Intent Classifier
├── Part 5: Train Risk Classifier
├── Part 6: Test Emotion Classifier
├── Part 7: Test Intent Classifier
├── Part 8: Test Risk Classifier
└── Part 9: Complete Integration & Chat Interface
```

### Output Directories

- `emotion_classifier/`: Saved emotion classification model
- `intent_classifier/`: Saved intent classification model
- `risk_classifier/`: Saved risk classification model
- `joi_conversations/`: Logged conversation JSON files

## Conversation Flow

1. **User Input**: Message received
2. **Classification**: All three classifiers analyze input simultaneously
3. **Risk Check**: Crisis detection triggers safety protocols if needed
4. **Context Building**: Classifications + history formatted for GPT-4o
5. **Response Generation**: Empathetic reply generated with context awareness
6. **Safety Action**: Crisis resources provided if risk detected
7. **History Update**: Conversation logged for continuity

## Conversation Logging

Each conversation is saved as JSON with:
- Timestamp
- User messages
- JOI responses
- Emotion labels
- Intent classifications
- Risk levels
- Metadata

## Educational Context

**Course**: DS-UA-301 - Advanced Topics in Data Science  
**Institution**: New York University  
**Focus Areas**:
- Natural Language Processing
- Transfer Learning
- Multi-model Systems
- Crisis Detection
- Ethical AI Design

## Future Enhancements

- [ ] Implement user authentication and personalization
- [ ] Add multi-language support
- [ ] Develop mobile application interface
- [ ] Integrate with professional mental health resources
- [ ] Implement reinforcement learning from therapist feedback
- [ ] Add voice interface capabilities
- [ ] Develop dashboard for therapist oversight

## Limitations & Disclaimers

- JOI is a **supportive tool**, not a replacement for professional mental health care
- Crisis intervention capabilities are limited to resource provision
- Classification accuracy depends on training data quality
- Response quality varies with input clarity
- No guarantee of therapeutic efficacy
- Not suitable as sole intervention for serious mental health conditions

## Acknowledgments

- EmpatheticDialogues dataset by Facebook AI Research
- Hugging Face Transformers library
- OpenAI GPT-4o API
- NYU Center for Data Science

## License

This project is developed for educational purposes as part of NYU coursework.

## Contact

For questions or feedback about this project, please reach out through NYU academic channels.

---

**Built with care for mental health support** 
