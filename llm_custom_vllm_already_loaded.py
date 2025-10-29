import os
import sys
import requests
import json
import re
from typing import List, Dict, Any
from collections import defaultdict
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
import seaborn as sns
from tqdm import tqdm

plt.switch_backend('agg')

if len(sys.argv) < 2:
    print("Usage: python llm_custom_vllm_already_loaded.py <model>")
    sys.exit(1)

MODEL = sys.argv[1]
SAVE_DIR = os.path.join("results", MODEL)
os.makedirs(SAVE_DIR, exist_ok=True)


class ImprovedReasoningEvaluator:
    def __init__(self, model_name: str, api_url: str):
        self.model_name = model_name
        self.api_url = api_url
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

    def generate_embedding(self, text: str) -> List[float]:
        return self.sentence_model.encode([text])[0].tolist()

    def evaluate_reasoning(self, problem: Dict[str, Any], runs: int = 3) -> Dict[str, Any]:
        scores = []
        solutions = []
        for _ in range(runs):
            try:
                response = requests.post(
                    self.api_url,
                    headers={"Content-Type": "application/json"},
                    json={
                        "model": self.model_name,
                        "prompt": f"Solve this problem step by step: {problem['problem']}",
                        "max_tokens": 300,
                        "temperature": 0.2
                    },
                    timeout=30
                )
                response.raise_for_status()
                result = response.json()
                model_solution = result['choices'][0]['text']
                solutions.append(model_solution)

                score = self.calculate_score(model_solution, problem['solution'])
                scores.append(score)
            except Exception as e:
                print(f"Error in API call: {str(e)}")
                return None

        step_scores = self.evaluate_steps(solutions[0], problem['solution_steps'])
        
        return {
            "average_score": np.mean(scores),
            "score_std": np.std(scores),
            "solutions": solutions,
            "step_scores": step_scores,
            "average_step_score": np.mean(step_scores) if step_scores else None
        }

    def calculate_score(self, model_solution: str, correct_solution: str) -> float:
        model_embedding = self.generate_embedding(model_solution)
        solution_embedding = self.generate_embedding(correct_solution)
        similarity = cosine_similarity([model_embedding], [solution_embedding])[0][0]

        model_numbers = re.findall(r'\d+\.?\d*', model_solution)
        solution_numbers = re.findall(r'\d+\.?\d*', correct_solution)
        numeric_correctness = len(set(model_numbers) & set(solution_numbers)) / len(set(solution_numbers)) if solution_numbers else 1

        return (similarity + numeric_correctness) / 2

    def evaluate_steps(self, model_solution: str, solution_steps: List[str]) -> List[float]:
        model_steps = re.split(r'Step \d+:|^\d+\.\s', model_solution)
        model_steps = [step.strip() for step in model_steps if step.strip()]
        return [self.calculate_score(model_step, solution_step) for model_step, solution_step in zip(model_steps, solution_steps)]


def generate_problems():
    """Load problems from problems.json file."""
    with open("problems.json", "r", encoding="utf-8") as f:
        return json.load(f)

def analyze_results(evaluations: List[Dict[str, Any]], problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    analysis = {
        "overall_average": np.mean([eval["average_score"] for eval in evaluations if eval is not None]),
        "category_averages": defaultdict(list),
        "difficulty_averages": defaultdict(list),
        "step_accuracy": [],
        "consistency": []
    }
    
    for eval, problem in zip(evaluations, problems):
        if eval is not None:
            analysis["category_averages"][problem["category"]].append(eval["average_score"])
            analysis["difficulty_averages"][problem["difficulty"]].append(eval["average_score"])
            if eval["average_step_score"] is not None:
                analysis["step_accuracy"].append(eval["average_step_score"])
            analysis["consistency"].append(eval["score_std"])
    
    for category, scores in analysis["category_averages"].items():
        analysis["category_averages"][category] = np.mean(scores)
    for difficulty, scores in analysis["difficulty_averages"].items():
        analysis["difficulty_averages"][difficulty] = np.mean(scores)
    
    analysis["step_accuracy"] = np.mean(analysis["step_accuracy"]) if analysis["step_accuracy"] else None
    analysis["consistency"] = np.mean(analysis["consistency"]) if analysis["consistency"] else None
    
    return analysis


def plot_results(analysis: Dict[str, Any]):
    plt.figure(figsize=(12, 6))
    sns.barplot(x=list(analysis["category_averages"].keys()), y=list(analysis["category_averages"].values()))
    plt.title(f"Average Reasoning Scores by Category ({MODEL})")
    plt.xlabel("Category")
    plt.ylabel("Average Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "category_scores.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.barplot(x=list(analysis["difficulty_averages"].keys()), y=list(analysis["difficulty_averages"].values()))
    plt.title(f"Average Reasoning Scores by Difficulty ({MODEL})")
    plt.xlabel("Difficulty")
    plt.ylabel("Average Score")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "difficulty_scores.png"))
    plt.close()


def main():
    evaluator = ImprovedReasoningEvaluator(MODEL, "http://localhost:8000/v1/completions")
    problems = generate_problems()
    evaluations = []

    for problem in tqdm(problems, desc=f"Evaluating problems with {MODEL}"):
        evaluation = evaluator.evaluate_reasoning(problem)
        if evaluation:
            evaluations.append(evaluation)
            print(f"Problem: {problem['problem']}")
            print(f"Average Score: {evaluation['average_score']:.4f}")
            print(f"Score Std Dev: {evaluation['score_std']:.4f}")
            print(f"Step Scores: {[f'{score:.4f}' for score in evaluation['step_scores']]}\n")
        else:
            print(f"Failed to evaluate problem: {problem['problem']}\n")

    analysis = analyze_results(evaluations, problems)
    print(json.dumps(analysis, indent=2))
    plot_results(analysis)

    output_path = os.path.join(SAVE_DIR, "improved_reasoning_evaluation_results.json")
    with open(output_path, "w") as f:
        json.dump({
            "model": MODEL,
            "problems": problems,
            "evaluations": evaluations,
            "analysis": analysis
        }, f, indent=2)

    print(f"\n✅ Results saved to: {output_path}")


if __name__ == "__main__":
    main()



