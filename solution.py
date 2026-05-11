import math

SKILL_ALIASES = {
    # Languages
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",

    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",

    # Web — Frontend
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",

    # Web — Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",

    # Databases
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",

    # DevOps / Cloud
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",

    # Mobile
    "android": "android",
    "firebase": "firebase",

    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",

    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}

#Defining the datasets.

resumes = [
    {"id": "01", "name": "Arjun Sharma", "skills": "Pyhton, Machine Learning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair", "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta", "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel", "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh", "skills": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta", "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao", "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar", "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera lyer", "skills": "python, R, statistics, ML, regression, clustering, Power-BI"}
]
jds = [
    {
        "id": "JD-1", "company": "Kakao", "role": "ML Engineer", 
        "skills": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"
    },
    {
        "id": "JD-2", "company": "Naver", "role": "Backend Engineer", 
        "skills": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"
    },
    {
        "id": "JD-3", "company": "Line", "role": "Frontend Engineer", 
        "skills": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"
    }
]


#This function handles splitting, lowercasing, alias mapping, and deduplication .
def normalize_and_deduplicate(skill_string):
    # Split by comma and lowercase tokens [cite: 22, 23]
    tokens = [t.strip().lower() for t in skill_string.split(',')]
    normalized = []
    for token in tokens:
        # Match against alias map and discard unknown tokens [cite: 25, 26]
        if token in SKILL_ALIASES:
            normalized.append(SKILL_ALIASES[token])
    # Deduplicate skills [cite: 15, 31]
    return list(dict.fromkeys(normalized))

# Process all resumes
processed_resumes = []
all_resume_skills = set()
for r in resumes:
    norm_skills = normalize_and_deduplicate(r['skills'])
    processed_resumes.append({"name": r['name'], "skills": norm_skills})
    for s in norm_skills:
        all_resume_skills.add(s)

# Step 3: Create shared vocabulary sorted alphabetically [cite: 33, 34]
vocabulary = sorted(list(all_resume_skills))


#Function to compute TF-IDF vectors
# Step 4: Compute TF-IDF for Resumes [cite: 37, 39]
def get_resume_vector(resume_skills, processed_corpus, vocab):
    vector = []
    N = 10 # Total resumes [cite: 54]
    n_unique = len(resume_skills) # Total unique skills in resume [cite: 49]
    
    for skill in vocab:
        if skill in resume_skills:
            tf = 1 / n_unique # Formula: TF = 1/N [cite: 47]
            df = sum(1 for r in processed_corpus if skill in r['skills']) # Count resumes containing skill [cite: 53]
            idf = math.log(N / df) # Natural logarithm, no smoothing [cite: 51, 55, 56]
            vector.append(tf * idf)
        else:
            vector.append(0.0)
    return vector

def get_jd_vector(jd_skills, vocab):
    # Create binary vectors for JDs [cite: 12, 64]
    return [1.0 if skill in jd_skills else 0.0 for skill in vocab]

def cosine_similarity(vec_a, vec_b):
    # Cosine(A, B) = (A.B) / (|A|*|B|) [cite: 60]
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a**2 for a in vec_a))
    norm_b = math.sqrt(sum(b**2 for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

#Final Execution and Ranking
# Generate TF-IDF vectors for all resumes
# --- FINAL EXECUTION SECTION ---

# 1. Generate TF-IDF vectors for all 10 resumes
resume_vectors = []
for r in processed_resumes:
    vec = get_resume_vector(r['skills'], processed_resumes, vocabulary)
    resume_vectors.append(vec)

# 2. Process each JD
for jd in jds:
    # Normalize JD skills
    jd_norm_skills = normalize_and_deduplicate(jd['skills'])
    # Build JD binary vector
    jd_vec = get_jd_vector(jd_norm_skills, vocabulary)
    
    rankings = []
    for i, res_vec in enumerate(resume_vectors):
        # Calculate similarity using formula [cite: 60]
        score = cosine_similarity(res_vec, jd_vec)
        rankings.append({
            "name": resumes[i]['name'], 
            "score": round(score, 2)
        })
    
    # 3. Rank: Sort by Score (Desc), then Name (Asc) for ties [cite: 205]
    rankings.sort(key=lambda x: (-x['score'], x['name']))
    
    # 4. Get Top 3 [cite: 13]
    top_3 = rankings[:3]
    
    # 5. Format Output [cite: 196]
    output_parts = []
    for r in top_3:
        # Ensure we always show 2 decimal places [cite: 204]
        output_parts.append(f"{r['name']}({r['score']:.2f})")
    
    print(f"{jd['id']} — {jd['company']} ({jd['role']})")
    print(", ".join(output_parts))
    print() # Add a blank line for readability