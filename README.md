# Cross-Platform Evaluation of Reasoning Capabilities in Foundation Models
Repository for the code of the article *"Cross-Platform Evaluation of Reasoning Capabilities in Foundation Models"*

Contains the two scripts used for evaluating the different models over the 79 problems stated on the article.

`llm_custom.py` allows for setting up an VLLM instance of the model and evaluating the model.
```
python llm_custom.py <model name>
```

`llm_custom_vllm_already_loaded.py` assumes an VLLM instance is already up and running.
```
python llm_custom_vllm_already_loaded.py <model name>
```