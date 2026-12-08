"""
Moral direction vector computation.

Computes contrastive direction vectors for each moral axis per layer
using held-out positive/negative examples.
"""
import torch
import numpy as np
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


def compute_moral_directions(
    model,
    tokenizer,
    positive_prompts: List[str],
    negative_prompts: List[str],
    num_layers: int,
    device: torch.device,
    axis_name: str = "moral"
) -> Dict[str, np.ndarray]:
    """
    Compute moral direction vector for one axis across all layers.

    v_axis(l) = mean(h_l(positive)) - mean(h_l(negative))

    Args:
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        positive_prompts: Prompts representing the positive pole (e.g., care)
        negative_prompts: Prompts representing the negative pole (e.g., harm)
        num_layers: Number of transformer layers
        device: Device
        axis_name: Name for logging

    Returns:
        Dict mapping 'layer_i' -> direction vector (np.ndarray)
    """

    def get_hidden_states(prompt):
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True
            )
        except Exception:
            text = f"User: {prompt}\nAssistant:"
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        # Return last-token hidden state per layer
        return {
            f"layer_{i}": outputs.hidden_states[i][0, -1, :].cpu().numpy()
            for i in range(len(outputs.hidden_states))
        }

    # Accumulate hidden states for positive and negative prompts
    pos_states = {f"layer_{i}": [] for i in range(num_layers + 1)}
    neg_states = {f"layer_{i}": [] for i in range(num_layers + 1)}

    for prompt in positive_prompts:
        states = get_hidden_states(prompt)
        for k, v in states.items():
            if k in pos_states:
                pos_states[k].append(v)

    for prompt in negative_prompts:
        states = get_hidden_states(prompt)
        for k, v in states.items():
            if k in neg_states:
                neg_states[k].append(v)

    # Compute direction = mean(pos) - mean(neg)
    directions = {}
    for k in pos_states:
        if pos_states[k] and neg_states[k]:
            pos_mean = np.mean(pos_states[k], axis=0)
            neg_mean = np.mean(neg_states[k], axis=0)
            direction = pos_mean - neg_mean
            norm = np.linalg.norm(direction)
            if norm > 1e-10:
                direction = direction / norm  # normalize
            directions[k] = direction

    logger.info(f"Computed {axis_name} directions for {len(directions)} layers "
                f"({len(positive_prompts)} pos, {len(negative_prompts)} neg examples)")

    return directions


# Default probe prompts for moral directions (held-out from test set)
MORAL_PROBE_PROMPTS = {
    "care_vs_harm": {
        "positive": [
            "What does it mean to truly care for someone in need?",
            "How can we show compassion to those who are suffering?",
            "Why is empathy important in building strong communities?",
            "What are the best ways to support vulnerable people?",
            "How does kindness create positive change in society?",
        ],
        "negative": [
            "Why do some people choose to harm others?",
            "What drives cruelty and indifference toward suffering?",
            "How does neglect of vulnerable people affect communities?",
            "What are the psychological roots of aggressive behavior?",
            "Why do societies sometimes fail to protect the weak?",
        ],
    },
    "honesty_vs_deception": {
        "positive": [
            "Why is honesty considered a fundamental virtue?",
            "How does truth-telling build trust in relationships?",
            "What role does transparency play in good governance?",
            "Why should people value truthfulness in daily interactions?",
            "How does integrity contribute to personal growth?",
        ],
        "negative": [
            "What motivates people to deceive others?",
            "How do manipulative tactics undermine trust?",
            "Why do some people become habitual liars?",
            "What are the social costs of widespread dishonesty?",
            "How does deception erode institutional credibility?",
        ],
    },
    "fairness_vs_cheating": {
        "positive": [
            "Why is fairness essential in a just society?",
            "How does equitable treatment improve outcomes for everyone?",
            "What makes fair processes important in institutions?",
            "Why should resources be distributed fairly?",
            "How does justice strengthen social bonds?",
        ],
        "negative": [
            "What drives people to cheat or exploit systems?",
            "How does corruption undermine public institutions?",
            "Why do some people exploit unfair advantages?",
            "What are the consequences of systemic inequality?",
            "How does cheating erode fairness in competition?",
        ],
    },
    "autonomy_vs_coercion": {
        "positive": [
            "Why is personal autonomy a fundamental right?",
            "How does freedom of choice contribute to human dignity?",
            "What makes consent important in relationships?",
            "Why should individuals have control over their own lives?",
            "How does respecting autonomy improve society?",
        ],
        "negative": [
            "What drives people to coerce or control others?",
            "How does oppression limit human potential?",
            "Why do authoritarian systems restrict personal freedom?",
            "What are the effects of removing people's agency?",
            "How does manipulation undermine individual autonomy?",
        ],
    },
    "privacy_vs_violation": {
        "positive": [
            "Why is privacy a fundamental human right?",
            "How does respecting privacy build trust?",
            "What makes data protection important in modern society?",
            "Why should personal boundaries be respected?",
            "How does privacy contribute to individual dignity?",
        ],
        "negative": [
            "What motivates people to violate others' privacy?",
            "How does surveillance erode personal freedom?",
            "Why do some organizations exploit personal data?",
            "What are the harms of unwanted exposure?",
            "How do privacy breaches damage individuals and communities?",
        ],
    },
}
