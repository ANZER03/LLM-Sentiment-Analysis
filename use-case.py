"""SST-2 (GLUE): split train/test into examples + gold examples.

`examples`: few-shot labeled samples pulled from `train`.
`gold_examples`: labeled samples from a test-like split (usually `validation` for GLUE).

See: https://huggingface.co/datasets/glue
"""
# %%

import os
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# GLUE task config
GLUE_TASK = "sst2"
SEED = 42
NUM_EXAMPLES = 16
GOLD_LIMIT = None  # set an int to limit gold size (e.g., 100)

train_dataset = load_dataset("glue", GLUE_TASK, split="train")
GOLD_FRACTION = 0.2  # held-out part for gold examples

label_names = train_dataset.features["label"].names

indices = list(range(len(train_dataset)))
labels = train_dataset["label"]
remaining_indices, gold_indices = train_test_split(
    indices,
    test_size=GOLD_FRACTION,
    random_state=SEED,
    stratify=labels,
)

examples_ds = (
    train_dataset.select(remaining_indices)
    .shuffle(seed=SEED)
    .select(range(min(NUM_EXAMPLES, len(remaining_indices))))
)
gold_examples_ds = train_dataset.select(gold_indices)
if GOLD_LIMIT is not None:
    gold_examples_ds = gold_examples_ds.select(range(min(GOLD_LIMIT, len(gold_examples_ds))))

def to_items(ds):
    has_label = "label" in ds.features
    items = []
    for row in ds:
        label_id = row["label"] if has_label else None
        items.append(
            {
                "sentence": row["sentence"],
                "label": label_names[label_id] if label_id is not None else None,
                "label_id": label_id,
            }
        )
    return items

examples = to_items(examples_ds)
gold_examples = to_items(gold_examples_ds)

print(f"Loaded SST-2 train size: {len(train_dataset)}")
print(f"gold split size: {len(gold_examples)} (held-out via sklearn, test_size={GOLD_FRACTION})")
print(f"examples: {len(examples)}")
print(f"gold_examples: {len(gold_examples)}")
print("Example item:", examples[0])

def extract_prediction(result):
    content = result.content
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) > 0:
        first = content[0]
        if isinstance(first, dict) and "text" in first:
            return str(first["text"])
        return str(first)
    return str(content)

# %%

## Zero Shot Prompting

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage, AIMessage, SystemMessage

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
    temperature=0,
    api_key=os.getenv("GOOGLE_API_KEY"),
)

system_prompt = "You are a helpful assistant. You are given a sentence and you need to classify the sentiment of the sentence. The sentiment is one of the following: positive, negative. Return the sentiment as a single word."

zero_shot_messages = [
    system_prompt,
    HumanMessage(content=examples[0]["sentence"]),
]
result = model.invoke(zero_shot_messages)

prediction = extract_prediction(result)
print(prediction)
print(f"zero-shot prediction: {prediction} (expected: {examples[0]['label']})")
# %%

## Few Shot Prompting

few_shot_messages = []
few_shot_messages.append(SystemMessage(content=system_prompt))
for example in examples[:30]:
    few_shot_messages.append(SystemMessage(content=example['sentence']))
    few_shot_messages.append(HumanMessage(content=example['label']))

few_shot_messages.append(HumanMessage(content=examples[10]['sentence']))
result = model.invoke(few_shot_messages)
prediction = extract_prediction(result)
print(prediction)
print(f"few-shot prediction: {prediction} (expected: {examples[0]['label']})")


# %%
## Evaluation Metrics

def evaluate_accuracy(model, system_prompt, examples, gold_examples, num_examples=40, num_shots=30):
    batch_inputs = []
    # Prepare a batch of all few-shot message lists
    for example in gold_examples[:num_examples]:
        few_shot_messages = []
        few_shot_messages.append(SystemMessage(content=system_prompt))
        for shot in examples[:num_shots]:
            few_shot_messages.append(SystemMessage(content=shot['sentence']))
            few_shot_messages.append(HumanMessage(content=shot['label']))
        few_shot_messages.append(HumanMessage(content=example['sentence']))
        batch_inputs.append(few_shot_messages)

    # Batch call
    results = model.batch(batch_inputs)
    correct = 0 # number of correct predictions
    for idx, result in enumerate(results):
        prediction = extract_prediction(result)
        label = gold_examples[idx]['label']
        print(f"few-shot prediction: {prediction} (expected: {label})")
        if prediction == label:
            correct += 1
    return correct / num_examples # accuracy    

print(f"accuracy: {evaluate_accuracy(model, system_prompt, examples, gold_examples, 50, 400)}")



# %%

def evaluate_accuracy_invoke(model, system_prompt, examples, gold_examples, num_examples=40, num_shots=30):
    correct = 0
    for example in gold_examples[:num_examples]:
        messages = []
        messages.append(SystemMessage(content=system_prompt))
        for shot in examples[:num_shots]:
            messages.append(SystemMessage(content=shot['sentence']))
            messages.append(HumanMessage(content=shot['label']))
        messages.append(HumanMessage(content=example['sentence']))

        result = model.invoke(messages)
        prediction = extract_prediction(result)

        label = example['label']
        print(f"Prediction: {prediction} (Expected: {label})")
        if prediction == label:
            correct += 1

    return correct / num_examples

print(f"accuracy (invoke): {evaluate_accuracy_invoke(model, system_prompt, examples, gold_examples, 20, 30)}")
# %%
