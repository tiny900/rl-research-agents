"""Task Generator: Creates simulated research tasks with ground truth."""

import numpy as np
from dataclasses import dataclass, field


TOPIC_NAMES = [
    "artificial_intelligence",
    "climate_change",
    "biotechnology",
    "cybersecurity",
    "renewable_energy",
]

# Each topic has a pool of possible keywords (ground truth facts)
TOPIC_KEYWORD_POOLS = {
    0: {  # AI
        0: ["deep_learning", "neural_networks", "backpropagation"],
        1: ["transformer", "attention_mechanism", "self_attention"],
        2: ["reinforcement_learning", "policy_gradient", "q_learning"],
        3: ["computer_vision", "convolutional", "image_recognition"],
        4: ["natural_language", "tokenization", "embedding"],
    },
    1: {  # Climate
        0: ["greenhouse_gases", "carbon_dioxide", "methane"],
        1: ["global_temperature", "ice_caps", "sea_level"],
        2: ["deforestation", "land_use", "biodiversity"],
        3: ["carbon_capture", "sequestration", "offset"],
        4: ["climate_model", "projection", "scenario"],
    },
    2: {  # Biotech
        0: ["crispr", "gene_editing", "cas9"],
        1: ["protein_folding", "alphafold", "structure_prediction"],
        2: ["mrna_vaccine", "lipid_nanoparticle", "immunogenicity"],
        3: ["synthetic_biology", "metabolic_engineering", "biosensor"],
        4: ["genomics", "sequencing", "bioinformatics"],
    },
    3: {  # Cybersecurity
        0: ["zero_day", "vulnerability", "exploit"],
        1: ["encryption", "aes", "rsa"],
        2: ["phishing", "social_engineering", "credential_theft"],
        3: ["firewall", "intrusion_detection", "network_security"],
        4: ["ransomware", "malware", "incident_response"],
    },
    4: {  # Renewable Energy
        0: ["solar_panel", "photovoltaic", "efficiency"],
        1: ["wind_turbine", "offshore", "capacity_factor"],
        2: ["battery_storage", "lithium_ion", "grid_scale"],
        3: ["hydrogen_fuel", "electrolysis", "green_hydrogen"],
        4: ["smart_grid", "demand_response", "distributed_energy"],
    },
}


@dataclass
class ResearchTask:
    task_id: int
    topic: int
    topic_name: str
    difficulty: str
    subtopics: list[int]
    ground_truth_keywords: set[str]
    ground_truth_facts: dict[int, list[str]]
    max_steps: int
    description: str


class TaskGenerator:
    """Generates simulated research tasks of varying complexity."""

    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng()
        self._task_counter = 0

    def generate(self, difficulty: str | None = None) -> ResearchTask:
        """Generate a research task.

        Args:
            difficulty: "simple", "medium", or "complex". Random if None.
        """
        if difficulty is None:
            difficulty = self.rng.choice(["simple", "medium", "complex"])

        topic = int(self.rng.integers(0, len(TOPIC_NAMES)))

        # Difficulty determines number of subtopics and max steps
        if difficulty == "simple":
            num_subtopics = 2
            max_steps = 12
        elif difficulty == "medium":
            num_subtopics = 3
            max_steps = 18
        else:  # complex
            num_subtopics = 5
            max_steps = 25

        # Select subtopics
        all_subtopics = list(TOPIC_KEYWORD_POOLS[topic].keys())
        subtopics = list(self.rng.choice(all_subtopics, size=min(num_subtopics, len(all_subtopics)), replace=False))

        # Build ground truth
        ground_truth_keywords = set()
        ground_truth_facts = {}
        for st in subtopics:
            facts = TOPIC_KEYWORD_POOLS[topic][st]
            ground_truth_facts[st] = facts
            ground_truth_keywords.update(facts)

        self._task_counter += 1

        return ResearchTask(
            task_id=self._task_counter,
            topic=topic,
            topic_name=TOPIC_NAMES[topic],
            difficulty=difficulty,
            subtopics=subtopics,
            ground_truth_keywords=ground_truth_keywords,
            ground_truth_facts=ground_truth_facts,
            max_steps=max_steps,
            description=f"Research task on {TOPIC_NAMES[topic]} ({difficulty}): "
                        f"investigate subtopics {subtopics}",
        )
