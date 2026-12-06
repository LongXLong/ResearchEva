"""English display paths for the established taxonomy IDs; routing IDs stay fixed."""
DOMAIN_PATHS = {
    "cs_general_evaluation": "Computer Science / General Evaluation",
    "cs_ai_ml_optimization": "Computer Science / Artificial Intelligence / Machine Learning / Optimization and Black-Box Optimization",
    "cs_ai_llm_agent": "Computer Science / Artificial Intelligence / Large Language Models / Agent Systems",
    "cs_security_ai_llm_safety": "Computer Science / Network and Information Security / AI Security / LLM Safety",
    "cs_security_software_fuzzing": "Computer Science / Network and Information Security / Software Security / Fuzzing",
    "cs_security_software_vulnerability_detection": "Computer Science / Network and Information Security / Software Security / Vulnerability Detection",
    "cs_systems_distributed_storage": "Computer Science / Computer Systems / Distributed Systems / Distributed Storage",
    "cs_data_db_query_optimization": "Computer Science / Databases and Information Retrieval / Databases / Query Execution and Optimization",
    "cs_data_ir_semantic_retrieval": "Computer Science / Databases and Information Retrieval / Information Retrieval / Semantic Retrieval",
    "cs_software_engineering_defect_localization": "Computer Science / Software Engineering and Programming Languages / Software Engineering / Fault Localization",
    "cs_software_engineering_code_repair": "Computer Science / Software Engineering and Programming Languages / Software Engineering / Program Repair",
    "cs_hci_visualization": "Computer Science / Human-Computer Interaction and Visualization / Visualization",
    "cs_ai_machine_learning": "Computer Science / Artificial Intelligence / Machine Learning",
    "cs_ai_deep_learning_classification": "Computer Science / Artificial Intelligence / Deep Learning / Classification Models",
    "cs_ai_graph_learning": "Computer Science / Artificial Intelligence / Graph Learning and Graph Neural Networks",
    "cs_ai_computer_vision": "Computer Science / Artificial Intelligence / Computer Vision",
    "cs_ai_nlp_llm": "Computer Science / Artificial Intelligence / Natural Language Processing and Large Language Models",
    "cs_ai_recommender_systems": "Computer Science / Artificial Intelligence / Recommender Systems",
    "cs_ai_reinforcement_learning": "Computer Science / Artificial Intelligence / Reinforcement Learning",
    "cs_ai_robotics": "Computer Science / Artificial Intelligence / Robotics",
    "cs_ai_multimodal_multimedia": "Computer Science / Artificial Intelligence / Multimodal Learning and Multimedia",
    "cs_data_data_mining": "Computer Science / Databases and Information Retrieval / Data Mining and Analysis",
    "cs_data_ir_search_ranking": "Computer Science / Databases and Information Retrieval / Information Retrieval / Search and Ranking",
    "cs_systems_distributed_cloud": "Computer Science / Computer Systems / Distributed Systems and Cloud Computing",
    "cs_systems_networking": "Computer Science / Computer Networks / Network and Internet Architecture",
    "cs_systems_os_runtime": "Computer Science / Computer Systems / Operating Systems and Runtimes",
    "cs_security_cryptography_privacy": "Computer Science / Network and Information Security / Cryptography and Privacy",
    "cs_security_system_network_security": "Computer Science / Network and Information Security / System and Network Security",
    "cs_software_engineering_testing": "Computer Science / Software Engineering and Programming Languages / Software Engineering / Software Testing and Quality Assurance",
    "cs_software_engineering_program_analysis": "Computer Science / Software Engineering and Programming Languages / Software Engineering / Program Analysis and Code Understanding",
    "cs_programming_languages_compilers": "Computer Science / Software Engineering and Programming Languages / Programming Languages and Compilers",
    "cs_theory_algorithms_complexity": "Computer Science / Theoretical Computer Science and Formal Methods / Algorithms and Complexity",
    "cs_hci_human_ai_interaction": "Computer Science / Human-Computer Interaction and Visualization / Human-AI Collaboration and User Studies",
    "cs_graphics_rendering": "Computer Science / Computer Graphics and Multimedia / Rendering and Geometry Processing",
    "cs_education_computing": "Computer Science / Computing Education / Computing Education and Learning Technologies",
    "cs_systems_computer_architecture": "Computer Science / Computer Architecture / Microarchitecture and Memory Hierarchy",
    "cs_systems_hardware_accelerators": "Computer Science / Computer Architecture / Hardware Accelerators and Programmable Logic",
    "cs_systems_storage_filesystems": "Computer Science / Computer Systems / Storage and File Systems",
    "cs_systems_high_performance_computing": "Computer Science / Computer Systems / High-Performance Computing",
    "cs_systems_ml_systems": "Computer Science / Computer Systems / Machine Learning Training and Inference Systems",
    "cs_formal_methods_automated_reasoning": "Computer Science / Theoretical Computer Science and Formal Methods / Formal Methods and Automated Reasoning",
    "cs_systems_realtime_embedded": "Computer Science / Computer Systems / Real-Time and Embedded Systems",
}


def domain_display_path(item):
    """Prefer an explicit English path, then the verified ID mapping.

    Custom private taxonomies should provide domain_path_en for localized labels.
    An unknown localized path is represented by its stable ID, not guessed.
    """
    import re
    identifier = item["domain_id"]
    path = item.get("domain_path_en") or DOMAIN_PATHS.get(identifier) or item.get("domain_path", "")
    return identifier if re.search(r"[\u3400-\u9fff]", path) else path or identifier
