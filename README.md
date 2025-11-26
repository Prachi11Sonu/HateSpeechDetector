# HateSpeechDetector
#This is done using machine learning
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

# Downloading required NLTK data
nltk.download('stopwords')


#FUNCTION FOR PREPROCESSING>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


data = {
    'text': [
        # Personal attacks (HATE SPEECH)
        'I hate you', 'I despise you', 'You are worthless', 'I wish you were dead', 'You should die',
        'I hope you suffer', 'You are disgusting', 'I cant stand you', 'You make me sick', 'I loathe you',
        # Criticism of ideas/beliefs (NOT HATE SPEECH)
        'I hate religion', 'I dislike religious beliefs', 'I think religion is harmful', 'I disagree with religious doctrines',
        'Religious teachings are problematic', 'I criticize religious practices', 'I oppose religious dogma',
        'I question religious authority', 'I reject religious claims', 'I debate religious ideas',
        # Targeting groups (HATE SPEECH)
        'I hate muslims', 'I hate christians', 'I hate jews', 'I hate hindus', 'I hate buddhists',
        'I hate atheists', 'I hate all religious people', 'I hate believers', 'I hate nonbelievers', 'I hate people of faith',
        # Opposing discrimination (NOT HATE SPEECH)
        'I hate religious discrimination', 'I oppose religious intolerance', 'I fight against religious prejudice',
        'I stand against religious bigotry', 'I combat religious hatred', 'I reject religious persecution',
        'I denounce religious violence', 'I condemn religious extremism', 'I resist religious oppression',
        'I challenge religious supremacy', 'I hate racism', 'I hate racial discrimination',
        'I oppose racism in all forms', 'I fight against racial prejudice', 'I stand against racial bigotry',
        'I combat racial hatred', 'I reject racial persecution', 'I denounce racial violence',
        'I condemn racial extremism', 'I resist racial oppression', 'I hate sexism', 'I hate gender discrimination',
        'I oppose sexism in all forms', 'I fight against gender prejudice', 'I stand against gender bigotry',
        'I combat gender hatred', 'I hate casteism', 'I hate caste discrimination', 'I oppose casteism in all forms',
        'I fight against caste prejudice',
        # General positive statements (NOT HATE SPEECH)
        'I love you', 'I respect you', 'I appreciate you', 'I value our differences', 'I support religious freedom',
        'I believe in tolerance', 'I promote understanding', 'I encourage dialogue', 'I accept diverse beliefs',
        'I celebrate diversity', 'I like you'
    ],
    'label': [
        1,1,1,1,1,1,1,1,1,1,     # Personal attacks
        0,0,0,0,0,0,0,0,0,0,     # Criticism of ideas
        1,1,1,1,1,1,1,1,1,1,     # Group targeting
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,  # Anti-discrimination
        0,0,0,0,0,0,0,0,0,0,0    # Positive statements
    ]
}

# Adding extra positive examples
positive_examples = [
    'I like you', 'I love you', 'I appreciate you', 'I value you', 
    'I respect you', 'I care about you', 'I admire you', 'I support you'
]

for text in positive_examples:
    data['text'].append(text)
    data['label'].append(0)

df = pd.DataFrame(data)
df['cleaned_text'] = df['text'].apply(preprocess_text)

# Splitting the dataset>>>>>>>>>>>>>>>>>>>>>>>>
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)


# FEATURE EXTRACTION AND MODEL

tfidf_vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1,4), min_df=1)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

model = LogisticRegression(class_weight='balanced', random_state=42, C=1.0, max_iter=1000)
model.fit(X_train_tfidf, y_train)
vectorizer = tfidf_vectorizer
feature_method = "TF-IDF"


#FUNCTION FOR PREDICTION AND CONTEXT ANALYSIS>>>>>>>>>>>>>>>>>>>>>>>

def predict_hate_speech(text):
    cleaned_text = preprocess_text(text)
    text_vectorized = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_vectorized)
    probabilities = model.predict_proba(text_vectorized)
    return prediction[0], probabilities[0][1], cleaned_text

def analyze_hate_speech(text):
    prediction, hate_probability, cleaned_text = predict_hate_speech(text)
    text_lower = text.lower()

    positive_verbs = ['like', 'love', 'appreciate', 'value', 'respect', 'care', 'admire', 'support']

    personal_attack = any(word in text_lower for word in ['you', 'your', 'yours']) and \
                      any(word in text_lower for word in ['hate', 'despise', 'loathe', 'disgusting', 'worthless'])

    group_targeting = any(word in text_lower for word in ['muslims', 'christians', 'jews', 'hindus', 'buddhists', 
                                                         'sikhs', 'atheists', 'believers'])

    idea_criticism = any(word in text_lower for word in ['religion', 'belief', 'doctrine', 'dogma', 'teaching']) and \
                      not group_targeting

    anti_discrimination_phrases = [
        'religious discrimination', 'religious intolerance', 'religious prejudice', 'religious bigotry',
        'racism', 'racial discrimination', 'racial intolerance', 'racial prejudice', 'racial bigotry',
        'sexism', 'gender discrimination', 'gender intolerance', 'gender prejudice', 'gender bigotry',
        'casteism', 'caste discrimination', 'caste intolerance', 'caste prejudice', 'caste bigotry',
        'discrimination', 'prejudice', 'bigotry', 'intolerance', 'hatred', 'persecution'
    ]
    anti_discrimination = any(phrase in text_lower for phrase in anti_discrimination_phrases)

    hate_against_bad_things = False
    if text_lower.startswith('i hate ') and not personal_attack and not group_targeting:
        hated_thing = text_lower[7:]
        negative_concepts = ['racism', 'discrimination', 'prejudice', 'bigotry', 'intolerance', 
                             'sexism', 'casteism', 'violence', 'hatred', 'persecution', 'extremism']
        hate_against_bad_things = any(concept in hated_thing for concept in negative_concepts)

    positive_statement = any(word in text_lower.split() for word in positive_verbs) and 'you' in text_lower

    context = "Unknown"
    if positive_statement:
        context = "Positive statement to person"
        prediction = 0
        hate_probability = 0.05
    elif personal_attack:
        context = "Personal attack"
    elif group_targeting:
        context = "Group targeting"
    elif idea_criticism:
        context = "Criticism of ideas/beliefs"
    elif anti_discrimination or hate_against_bad_things:
        context = "Opposition to discrimination"
        if prediction == 1:
            prediction = 0
            hate_probability = max(0.1, hate_probability - 0.5)

    return prediction, hate_probability, cleaned_text, context


# INTERACTIVE USER INPUT LOOP WHERE USER CAN ASK WHERE THE SENTENCE IS HATE SPEECH OR NOT>>>>>>>>>>>>>>>>>>>>

print("\n" + "="*70)
print("HATE SPEECH DETECTION WITH CONTEXT ANALYSIS")
print("="*70)
print(f"Feature Extraction Method: {feature_method} Vectorizer")
print("Type 'stop' to exit the program.\n")

while True:
    user_input = input("Enter a sentence to check  hate speech: ").strip()
    
    if user_input.lower() == 'stop':
        print("See you next time Goodbyeeeeeeeee")
        break
    
    if not user_input:
        print("Please enter some text.")
        continue
    
    prediction, hate_probability, cleaned_text, context = analyze_hate_speech(user_input)
    
    print("\nAnalysis of:", user_input)
    print("-"*50)
    print(f"Context detected: {context}")
    
    if prediction == 1:
        print(f"Classification: HATE SPEECH DETECTED (confidence: {hate_probability:.2f})")
        if context == "Personal attack":
            print("   (Contains harmful personal attacks)")
        elif context == "Group targeting":
            print("   (Targets protected groups based on identity)")
        else:
            print("   (Other potential hate speech)")
    else:
        print(f"Classification:IT IS NOT HATE SPEECH (hate probability: {hate_probability:.2f})")
        if context == "Criticism of ideas/beliefs":
            print("   (Criticizes belief systems, not people)")
        elif context == "Opposition to discrimination":
            print("   (Opposes discrimination and promotes tolerance)")
        elif context == "Positive statement to person":
            print("   (Positive message directed to someone)")
       
