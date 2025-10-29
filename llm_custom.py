import os
import subprocess
import time
import json
import requests
import signal
from tqdm import tqdm
from collections import defaultdict
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import re
import psutil
import sys

plt.switch_backend('agg')


class ImprovedReasoningEvaluator:
    def __init__(self, model_name: str, api_url: str):
        self.model_name = model_name
        self.api_url = api_url
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

    def generate_embedding(self, text):
        return self.sentence_model.encode([text])[0].tolist()

    def calculate_score(self, model_solution, correct_solution):
        model_emb = self.generate_embedding(model_solution)
        sol_emb = self.generate_embedding(correct_solution)
        similarity = cosine_similarity([model_emb], [sol_emb])[0][0]

        model_nums = re.findall(r'\d+\.?\d*', model_solution)
        sol_nums = re.findall(r'\d+\.?\d*', correct_solution)
        numeric_correctness = len(set(model_nums) & set(sol_nums)) / len(set(sol_nums)) if sol_nums else 1

        return (similarity + numeric_correctness) / 2

    def evaluate_steps(self, model_solution, solution_steps):
        model_steps = re.split(r'Step \d+:|^\d+\.\s', model_solution)
        model_steps = [s.strip() for s in model_steps if s.strip()]
        return [self.calculate_score(ms, ss) for ms, ss in zip(model_steps, solution_steps)]

    def evaluate_reasoning(self, problem, runs=3):
        scores, solutions = [], []
        for _ in range(runs):
            try:
                response = requests.post(
                    self.api_url,
                    headers={"Content-Type": "application/json"},
                    json={
                        "model": self.model_name,
                        "prompt": f"Solve this problem step by step: {problem['problem']}",
                        "max_tokens": 300,
                        "temperature": 0.2,
                    },
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()
                model_solution = result['choices'][0]['text']
                solutions.append(model_solution)

                score = self.calculate_score(model_solution, problem['solution'])
                scores.append(score)
            except Exception as e:
                print(f"Error in API call for {self.model_name}: {str(e)}")
                return None

        step_scores = self.evaluate_steps(solutions[0], problem['solution_steps'])

        return {
            "average_score": np.mean(scores),
            "score_std": np.std(scores),
            "solutions": solutions,
            "step_scores": step_scores,
            "average_step_score": np.mean(step_scores) if step_scores else None,
        }


def generate_problems():
    """Load problems from problems.json file."""
    with open("problems.json", "r", encoding="utf-8") as f:
        return json.load(f)


def analyze_results(evaluations, problems):
    analysis = {
        "overall_average": np.mean([e["average_score"] for e in evaluations if e is not None]),
        "category_averages": defaultdict(list),
        "difficulty_averages": defaultdict(list),
        "step_accuracy": [],
        "consistency": [],
    }

    for e, p in zip(evaluations, problems):
        if e:
            analysis["category_averages"][p["category"]].append(e["average_score"])
            analysis["difficulty_averages"][p["difficulty"]].append(e["average_score"])
            if e["average_step_score"] is not None:
                analysis["step_accuracy"].append(e["average_step_score"])
            analysis["consistency"].append(e["score_std"])

    for k in analysis["category_averages"]:
        analysis["category_averages"][k] = np.mean(analysis["category_averages"][k])
    for k in analysis["difficulty_averages"]:
        analysis["difficulty_averages"][k] = np.mean(analysis["difficulty_averages"][k])

    analysis["step_accuracy"] = np.mean(analysis["step_accuracy"]) if analysis["step_accuracy"] else None
    analysis["consistency"] = np.mean(analysis["consistency"]) if analysis["consistency"] else None

    return analysis


def plot_results(analysis, model_name):
    os.makedirs(f"results/{model_name}", exist_ok=True)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=list(analysis["category_averages"].keys()), y=list(analysis["category_averages"].values()))
    plt.title(f"Average Reasoning Scores by Category ({model_name})")
    plt.xlabel("Category")
    plt.ylabel("Average Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"results/{model_name}/category_scores.png")
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.barplot(x=list(analysis["difficulty_averages"].keys()), y=list(analysis["difficulty_averages"].values()))
    plt.title(f"Average Reasoning Scores by Difficulty ({model_name})")
    plt.xlabel("Difficulty")
    plt.ylabel("Average Score")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"results/{model_name}/difficulty_scores.png")
    plt.close()


def run_vllm_and_evaluate(model):
    problems = generate_problems()

    print(f"\n🚀 Starting evaluation for {model}...\n")
    os.makedirs(f"results/{model}", exist_ok=True)

    cmd = ["vllm", "serve", model, "--port", "8000"]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"

    log_path = os.path.join(f"results/{model}", "vllm_launch.log")
    os.makedirs(f"results/{model}", exist_ok=True)

    print(f"🪶 Launching vLLM for {model}")
    print(f"📄 Live logs will be written to: {log_path}\n")

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    ready = False
    start_time = time.time()
    with open(log_path, "w", buffering=1) as log_file:
        for line in iter(proc.stdout.readline, ""):
            if not line:
                break
            print(f"[vLLM:{model}] {line.strip()}")
            log_file.write(line)
            log_file.flush()

            if ("Uvicorn running on" in line) or ("Application startup complete" in line):
                print(f"✅ vLLM for {model} appears to be ready.")
                ready = True
                break

            if time.time() - start_time > 90:
                print(f"❌ Timeout waiting for vLLM ({model}) to start.")
                break

    if not ready:
        try:
            r = requests.get("http://localhost:8000/v1/completions", timeout=5)
            ready = (r.status_code == 200)
        except Exception:
            ready = False

    if not ready:
        print(f"❌ Failed to start vLLM for {model}. Skipping.")
        proc.terminate()
        return

    evaluator = ImprovedReasoningEvaluator(model, "http://localhost:8000/v1/completions")
    evaluations = []

    for p in tqdm(problems, desc=f"Evaluating {model}"):
        res = evaluator.evaluate_reasoning(p)
        if res:
            evaluations.append(res)

    analysis = analyze_results(evaluations, problems)
    plot_results(analysis, model)

    with open(f"results/{model}/results.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": model,
            "problems": problems,
            "evaluations": evaluations,
            "analysis": analysis,
        }, f, indent=2)

    print(f"\n✅ Finished evaluation for {model}. Results saved to {model}/results.json")

    # Stop vLLM completely
    try:
        parent = psutil.Process(proc.pid)
        print(f"🛑 Stopping vLLM (PID {proc.pid}) and its children...")
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
        print("✅ All vLLM processes terminated successfully.")
    except Exception as e:
        print(f"⚠️ Error stopping vLLM process: {e}")


def main():
    if len(sys.argv) < 2:
        print("❌ Usage: python llm_custom.py <model_name>")
        sys.exit(1)

    model_name = sys.argv[1]
    run_vllm_and_evaluate(model_name)


if __name__ == "__main__":
    main()

