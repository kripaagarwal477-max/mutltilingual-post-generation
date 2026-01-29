import json
import random
from faker import Faker

# Initialize Faker for English data generation
fake = Faker("en_US")

# --- Configuration ---
NUM_POSTS = 5000  # Set this to the desired number of posts
OUTPUT_FILE = "linkedin_posts_dataset_en.json"

# --- Templates and Data Pools for Variety ---

CATEGORIES = [
    "Project Showcase", "Career Milestone", "Industry Insight", 
    "Hiring Announcement", "Company News", "Tech Tutorial", "Networking",
    "Opinion Piece", "Event Promotion"
]

DOMAINS = [
    "Software Engineering", "Data Science", "Marketing", 
    "Finance", "Healthcare", "Human Resources", "Sales", "Cybersecurity"
]

# English-only templates with placeholders {variable_name}
templates_en = {
    "Project Showcase": [
        "🚀 Thrilled to unveil our latest project: {project_name}! We leveraged {tech_stack} to solve {problem}. The results? A {metric_improvement}% improvement in {metric}. Big thanks to the amazing team at {company}! #Innovation #{domain_slug}",
        "Just pushed the final commit for {project_name}! This tool, built with {tech_stack}, helps businesses automate {business_process}. Check out the demo in the comments. Feedback is welcome! #OpenSource #{domain_slug}",
    ],
    "Career Milestone": [
        "I'm excited to share that I'm starting a new position as {job_title} at {company}! I'm incredibly grateful for my time at my previous company and looking forward to this new chapter. #NewBeginnings #CareerGrowth",
        "Happy to announce I've earned the {certification_name} certification! It was a challenging journey, but I learned so much about {skill_area}. Ready to apply these new skills! #AlwaysLearning #ProfessionalDevelopment",
    ],
    "Industry Insight": [
        "The future of {industry_topic} is being redefined by {emerging_tech}. Companies that fail to adapt risk being left behind. My take is that we'll see a huge shift towards {specific_trend} in the next 2-3 years. What are your thoughts? #{domain_slug} #FutureOfWork",
        "Just read a fascinating report on {industry_topic}. The key takeaway: {key_insight}. This has major implications for how we approach {business_process}. Link to the report in the comments. #Data #{domain_slug}",
    ],
    "Hiring Announcement": [
        "📢 We're hiring! My team at {company} is looking for a talented {job_title} to help us build the next generation of {product_type}. If you're passionate about {skill_area}, I'd love to chat. Apply here: [link] #Hiring #{domain_slug}Jobs",
        "Know any great {job_title}s? We're expanding our team at {company} and have several open roles. It's a fantastic place to work with a great culture. Feel free to DM me for details. #JoinOurTeam #Recruiting",
    ],
    "Opinion Piece": [
        "Hot take: {controversial_opinion}. While many in {domain} believe the opposite, the data shows a clear trend towards my view. We need to focus more on {solution_focus} rather than outdated methods. #FutureTrends #{domain_slug}",
        "Is {common_practice} still relevant in 2025? I'd argue it isn't. The landscape has changed, and it's time we embraced {new_methodology} for better outcomes. Let's discuss in the comments. #Innovation #Opinion"
    ]
}

# --- Helper function to generate dynamic content ---
def get_dynamic_content(domain):
    if domain == "Software Engineering":
        return {
            "{project_name}": fake.bs().title() + " Platform",
            "{tech_stack}": random.choice(["React, Node.js, and PostgreSQL", "Python with Django and Docker", "Kubernetes and Go"]),
            "{skill_area}": "cloud infrastructure",
            "{product_type}": "developer tools"
        }
    elif domain == "Data Science":
        return {
            "{project_name}": "Predictive Analytics Engine",
            "{tech_stack}": random.choice(["Python (Pandas, Scikit-learn)", "TensorFlow and Keras", "Apache Spark"]),
            "{skill_area}": "machine learning models",
            "{product_type}": "data dashboards"
        }
    elif domain == "Marketing":
        return {
            "{project_name}": "Q4 Content Strategy Initiative",
            "{tech_stack}": random.choice(["HubSpot and SEMrush", "Google Analytics and A/B Testing", "Contentful CMS"]),
            "{skill_area}": "SEO and content marketing",
            "{product_type}": "marketing campaigns"
        }
    # Default fallback
    return {
        "{project_name}": "Cross-functional Initiative",
        "{tech_stack}": "a variety of modern tools",
        "{skill_area}": "project management",
        "{product_type}": "customer solutions"
    }

# --- Main Generation Logic ---
def generate_linkedin_posts(num_posts):
    dataset = []
    for i in range(num_posts):
        domain = random.choice(DOMAINS)
        
        # Directly use English templates
        category = random.choice(list(templates_en.keys()))
        post_template = random.choice(templates_en[category])
        
        # Populate the template
        post_text = post_template
        
        # Generic placeholders
        replacements = {
            "{job_title}": fake.job(),
            "{company}": fake.company(),
            "{certification_name}": f"{domain} Professional Certificate",
            "{industry_topic}": f"{domain} trends",
            "{emerging_tech}": random.choice(["AI", "Blockchain", "Quantum Computing", "IoT"]),
            "{specific_trend}": random.choice(["hyper-personalization", "decentralized systems", "sustainable tech"]),
            "{key_insight}": fake.bs(),
            "{business_process}": random.choice(["customer onboarding", "supply chain logistics", "lead generation"]),
            "{problem}": random.choice(["inefficient workflows", "data silos", "poor user engagement"]),
            "{metric}": random.choice(["user retention", "conversion rates", "system performance"]),
            "{metric_improvement}": random.randint(15, 50),
            "{domain_slug}": domain.replace(" ", ""),
            "{controversial_opinion}": random.choice(["'move fast and break things' is dead", "most big data projects fail", "soft skills are more important than technical skills"]),
            "{solution_focus}": random.choice(["developer well-being", "foundational data quality", "empathetic leadership"]),
            "{common_practice}": random.choice(["the 9-to-5 workday", "traditional performance reviews", "waterfall project management"]),
            "{new_methodology}": random.choice(["an asynchronous-first model", "continuous feedback loops", "agile principles everywhere"]),
        }
        
        # Domain-specific placeholders
        domain_content = get_dynamic_content(domain)
        replacements.update(domain_content)
        
        for placeholder, value in replacements.items():
            post_text = post_text.replace(placeholder, str(value))
        
        # Create the JSON object for the post
        post_data = {
            "id": i,
            "text": post_text,
            "metadata": {
                "category": category,
                "domain": domain,
                "language": "en" # Hardcoded to English
            }
        }
        dataset.append(post_data)
        
    return dataset

# --- Execution ---
if __name__ == "__main__":
    print(f"Generating {NUM_POSTS} synthetic English LinkedIn posts...")
    generated_data = generate_linkedin_posts(NUM_POSTS)
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(generated_data, f, indent=4, ensure_ascii=False)
        
    print(f"✅ Successfully generated and saved dataset to {OUTPUT_FILE}")