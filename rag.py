#!/usr/bin/env python
# coding: utf-8


from pydantic import BaseModel, Field
from typing import List


import json
from time import time
from openai import OpenAI
import ingest
import random
import pandas as pd
from minsearch import Index

openai_client = OpenAI()
index = ingest.load_index()


prompt1_template = """
You are a nutrition expert generating evaluation questions.
For the exercise below, generate 2 questions that a user might ask.
Return the result as a JSON array with objects containing 'id' and 'question' fields.
""".strip()

entry_template = """
recipe_name: {recipe_name}
source: {source}
url: {url}
servings: {servings}
calories: {calories}
total_weight_g: {total_weight_g}
image_url: {image_url}
diet_labels: {diet_labels}
health_labels: {health_labels}
cautions: {cautions}
cuisine_type: {cuisine_type}
meal_type: {meal_type}
dish_type: {dish_type}
ingredient_lines: {ingredient_lines}
ingredients: {ingredients}
total_nutrients: {total_nutrients}
daily_values: {daily_values}
""".strip()
from tqdm.auto import tqdm
import json

df = pd.read_csv("./data/recipes-with-nutrition.csv")
# add an id column to the dataframe
df.insert(0, "id", range(1, len(df) + 1))
# delete the "digest" column from the dataframe
df.drop(columns=["digest"], inplace=True)
# keep only the first 1000 rows of the dataframe
# This runs very slowly, so we limit it to 1000 rows for now. We can run it on the full dataset later.
# If it takes too long, we can also run it on a smaller sample of the dataset.
df = df.head(1000)
df.to_csv("./data/recipes-with-nutrition-ids.csv", index=False)

documents = df.to_dict(orient="records")

index = Index(
    text_fields=["recipe_name"],
    keyword_fields=["id"],
)
index.fit(documents)

results = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    prompt = prompt1_template.format(**row.to_dict())
    response = openai_client.responses.create(
        model="gpt-5.4-mini", input=[{"role": "user", "content": prompt}]
    )
    questions = json.loads(response.output_text)
    for q in questions:
        q["id"] = row["id"]
        results.append(q)

df_questions = pd.DataFrame(results)
df_questions.to_csv("./data/ground-truth-retrieval.csv", index=False)


def build_prompt(query, search_results):
    context = ""
    for doc in search_results:
        context = context + entry_template.format(**doc) + "\n\n"
    prompt = entry_template.format(question=query, context=context).strip()
    return prompt


# In[5]:


df_question = pd.read_csv("data/ground-truth-retrieval.csv")
ground_truth = df_question.to_dict(orient="records")


# In[6]:


def hit_rate(relevance_total):
    cnt = 0
    for line in relevance_total:
        if True in line:
            cnt += 1
    return cnt / len(relevance_total)


def mrr(relevance_total):
    total_score = 0.0
    for line in relevance_total:
        for rank in range(len(line)):
            if line[rank]:
                total_score += 1 / (rank + 1)
                break
    return total_score / len(relevance_total)


def evaluate(ground_truth, search_function):
    relevance_total = []
    for q in tqdm(ground_truth):
        doc_id = q["id"]
        results = search_function(q)
        relevance = [d["id"] == doc_id for d in results]
        relevance_total.append(relevance)
    return {"hit_rate": hit_rate(relevance_total), "mrr": mrr(relevance_total)}


def search(query):

    boost = {
        "instructions": (0.0, 3.0),
        "recipe_name": (0.0, 3.0),
        "source": (0.0, 3.0),
        "url": (0.0, 3.0),
        "servings": (0.0, 3.0),
        "calories": (0.0, 3.0),
        "total_weight_g": (0.0, 3.0),
        "image_url": (0.0, 3.0),
        "diet_labels": (0.0, 3.0),
        "health_labels": (0.0, 3.0),
        "cautions": (0.0, 3.0),
        "cuisine_type": (0.0, 3.0),
        "meal_type": (0.0, 3.0),
        "dish_type": (0.0, 3.0),
        "ingredient_lines": (0.0, 3.0),
        "ingredients": (0.0, 3.0),
        "total_nutrients": (0.0, 3.0),
        "daily_values": (0.0, 3.0),
    }

    results = index.search(
        query=query, filter_dict={}, boost_dict=boost, num_results=10
    )

    return results


df_validation = df_question[:100]
df_test = df_question[100:]

gt_val = df_validation.to_dict(orient="records")
gt_test = df_test.to_dict(orient="records")


def minsearch_search(query, boost=None):
    if boost is None:
        boost = {}

    results = index.search(
        query=query, filter_dict={}, boost_dict=boost, num_results=10
    )
    return results


def simple_optimize(param_ranges, objective_function, n_iterations=10):
    best_params = None
    best_score = float("-inf")

    for _ in range(n_iterations):
        current_params = {}
        for field, (low, high) in param_ranges.items():
            current_params[field] = random.uniform(low, high)

        current_score = objective_function(current_params)

        if current_score > best_score:
            best_score = current_score
            best_params = current_params

    return best_params


param_ranges = {
    "instructions": (0.0, 3.0),
    "recipe_name": (0.0, 3.0),
    "source": (0.0, 3.0),
    "url": (0.0, 3.0),
    "servings": (0.0, 3.0),
    "calories": (0.0, 3.0),
    "total_weight_g": (0.0, 3.0),
    "image_url": (0.0, 3.0),
    "diet_labels": (0.0, 3.0),
    "health_labels": (0.0, 3.0),
    "cautions": (0.0, 3.0),
    "cuisine_type": (0.0, 3.0),
    "meal_type": (0.0, 3.0),
    "dish_type": (0.0, 3.0),
    "ingredient_lines": (0.0, 3.0),
    "ingredients": (0.0, 3.0),
    "total_nutrients": (0.0, 3.0),
    "daily_values": (0.0, 3.0),
}


def objective(boost_params):
    def search_function(q):
        return minsearch_search(q["question"], boost=boost_params)

    results = evaluate(gt_val, search_function)
    return results["hit_rate"]


best_params = simple_optimize(param_ranges, objective, n_iterations=20)
print("Best boost parameters:", best_params)


def search(query):

    boost = {
        "instructions": (0.0, 3.0),
        "recipe_name": (0.0, 3.0),
        "source": (0.0, 3.0),
        "url": (0.0, 3.0),
        "servings": (0.0, 3.0),
        "calories": (0.0, 3.0),
        "total_weight_g": (0.0, 3.0),
        "image_url": (0.0, 3.0),
        "diet_labels": (0.0, 3.0),
        "health_labels": (0.0, 3.0),
        "cautions": (0.0, 3.0),
        "cuisine_type": (0.0, 3.0),
        "meal_type": (0.0, 3.0),
        "dish_type": (0.0, 3.0),
        "ingredient_lines": (0.0, 3.0),
        "ingredients": (0.0, 3.0),
        "total_nutrients": (0.0, 3.0),
        "daily_values": (0.0, 3.0),
    }

    results = index.search(
        query=query, filter_dict={}, boost_dict=best_params, num_results=10
    )

    return results


def hit_rate(relevance_total):
    cnt = 0
    for line in relevance_total:
        if True in line:
            cnt += 1
    return cnt / len(relevance_total)


def mrr(relevance_total):
    total_score = 0.0
    for line in relevance_total:
        for rank in range(len(line)):
            if line[rank]:
                total_score += 1 / (rank + 1)
                break
    return total_score / len(relevance_total)


def evaluate(ground_truth, search_function):
    relevance_total = []
    for q in tqdm(ground_truth):
        doc_id = q["id"]
        results = search_function(q)
        relevance = [d["id"] == doc_id for d in results]
        relevance_total.append(relevance)
    return {"hit_rate": hit_rate(relevance_total), "mrr": mrr(relevance_total)}


df_validation = df_question[:100]
df_test = df_question[100:]

gt_val = df_validation.to_dict(orient="records")
gt_test = df_test.to_dict(orient="records")


def minsearch_search(query, boost=None):
    if boost is None:
        boost = {}

    results = index.search(
        query=query, filter_dict={}, boost_dict=boost, num_results=10
    )
    return results


def simple_optimize(param_ranges, objective_function, n_iterations=10):
    best_params = None
    best_score = float("-inf")

    for _ in range(n_iterations):
        current_params = {}
        for field, (low, high) in param_ranges.items():
            current_params[field] = random.uniform(low, high)

        current_score = objective_function(current_params)

        if current_score > best_score:
            best_score = current_score
            best_params = current_params

    return best_params


param_ranges = {
    "instructions": (0.0, 3.0),
    "recipe_name": (0.0, 3.0),
    "source": (0.0, 3.0),
    "url": (0.0, 3.0),
    "servings": (0.0, 3.0),
    "calories": (0.0, 3.0),
    "total_weight_g": (0.0, 3.0),
    "image_url": (0.0, 3.0),
    "diet_labels": (0.0, 3.0),
    "health_labels": (0.0, 3.0),
    "cautions": (0.0, 3.0),
    "cuisine_type": (0.0, 3.0),
    "meal_type": (0.0, 3.0),
    "dish_type": (0.0, 3.0),
    "ingredient_lines": (0.0, 3.0),
    "ingredients": (0.0, 3.0),
    "total_nutrients": (0.0, 3.0),
    "daily_values": (0.0, 3.0),
}


def objective(boost_params):
    def search_function(q):
        return minsearch_search(q["question"], boost=boost_params)

    results = evaluate(gt_val, search_function)
    return results["hit_rate"]


best_params = simple_optimize(param_ranges, objective, n_iterations=20)
print("Best boost parameters:", best_params)


evaluate(gt_test, lambda q: search(q["question"]))


prompt2_template = """
You are an expert evaluator for a RAG system.
Your task is to analyze the relevance of the generated answer to the given question.
Based on the relevance of the generated answer, you will classify it
as "NON_RELEVANT", "PARTLY_RELEVANT", or "RELEVANT".

Here is the data for evaluation:

Question: {question}
Generated Answer: {answer_llm}

Please analyze the content and context of the generated answer in relation to the question
and provide your evaluation in parsable JSON without using code blocks:

{{
  "Relevance": "NON_RELEVANT" | "PARTLY_RELEVANT" | "RELEVANT",
  "Explanation": "[Provide a brief explanation for your evaluation]"
}}
""".strip()


from openai import OpenAI

client = OpenAI()


def llm(prompt, model="gpt-4o-mini"):
    response = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


def rag(query, model="gpt-5.4-mini"):
    t0 = time()

    search_results = search(query)
    prompt = build_prompt(query, search_results)
    answer, token_stats = llm(prompt, model=model)

    relevance, rel_token_stats = evaluate_relevance(query, answer)

    t1 = time()
    took = t1 - t0

    openai_cost_rag = calculate_openai_cost(model, token_stats)
    openai_cost_eval = calculate_openai_cost(model, rel_token_stats)
    openai_cost = openai_cost_rag + openai_cost_eval

    return {
        "answer": answer,
        "model_used": model,
        "response_time": took,
        "relevance": relevance.get("Relevance", "UNKNOWN"),
        "relevance_explanation": relevance.get("Explanation", "Failed to parse"),
        "prompt_tokens": token_stats["prompt_tokens"],
        "completion_tokens": token_stats["completion_tokens"],
        "total_tokens": token_stats["total_tokens"],
        "eval_prompt_tokens": rel_token_stats["prompt_tokens"],
        "eval_completion_tokens": rel_token_stats["completion_tokens"],
        "eval_total_tokens": rel_token_stats["total_tokens"],
        "openai_cost": openai_cost,
    }


import json
from tqdm.auto import tqdm

df_sample = df_question.sample(n=200, random_state=1)
sample = df_sample.to_dict(orient="records")

evaluations = []

for record in tqdm(sample):
    question = record["question"]
    answer_llm = rag(question)

    prompt = prompt2_template.format(question=question, answer_llm=answer_llm)

    evaluation = llm(prompt)
    evaluation = json.loads(evaluation)

    evaluations.append((record, answer_llm, evaluation))


df_eval = pd.DataFrame(evaluations, columns=["record", "answer", "evaluation"])

df_eval["id"] = df_eval.record.apply(lambda d: d["id"])
df_eval["question"] = df_eval.record.apply(lambda d: d["question"])
df_eval["relevance"] = df_eval.evaluation.apply(lambda d: d["Relevance"])
df_eval["explanation"] = df_eval.evaluation.apply(lambda d: d["Explanation"])

df_eval.relevance.value_counts(normalize=True)


df_eval.to_csv("./data/rag-eval-gpt-5.4-mini.csv", index=False)


evaluations_gpt4o = []

for record in tqdm(sample):
    question = record["question"]
    answer_llm = rag(question, model="gpt-4o")

    prompt = prompt2_template.format(question=question, answer_llm=answer_llm)

    evaluation = llm(prompt)
    evaluation = json.loads(evaluation)

    evaluations_gpt4o.append((record, answer_llm, evaluation))

df_eval = pd.DataFrame(evaluations_gpt4o, columns=["record", "answer", "evaluation"])
df_eval["relevance"] = df_eval.evaluation.apply(lambda d: d["Relevance"])
df_eval.relevance.value_counts(normalize=True)

df_eval.to_csv("data/rag-eval-gpt-4o.csv", index=False)


def evaluate_relevance(question, answer):
    prompt = evaluation_prompt_template.format(question=question, answer=answer)
    evaluation, tokens = llm(prompt, model="gpt-5.4-mini")

    try:
        json_eval = json.loads(evaluation)
        return json_eval, tokens
    except json.JSONDecodeError:
        result = {"Relevance": "UNKNOWN", "Explanation": "Failed to parse evaluation"}
        return result, tokens


def calculate_openai_cost(model, tokens):
    openai_cost = 0
    if "gpt-5.4-mini" in model:
        openai_cost = (
            tokens["prompt_tokens"] * 0.15 + tokens["completion_tokens"] * 0.60
        ) / 1_000_000
    return openai_cost
