import praw
import json
import time

# --- Configuration ---
# !! IMPORTANT: FILL THESE IN FROM STEP 1 !!
CLIENT_ID = "D3wooL19cB1ogWGNBXte4g"
CLIENT_SECRET = "s_d7m8AUPlM23ivQ4b5a0JQjoBtH3g"
USER_AGENT = "LLM Scraper v1.0 by u/Both_Start_4154" # Use your actual username

# Total posts you want
TOTAL_POST_LIMIT = 50000 
# Max posts to pull from any single subreddit
POST_LIMIT_PER_SUB = 1000 
OUTPUT_FILE = "reddit_data_scraped.jsonl"

# We need 50+ subreddits to get 50,000 posts (50 * 1000 = 50k)
SUBREDDITS = [
    "careeradvice", "jobs", "cscareerquestions", "consulting", "sales", 
    "personalfinance", "AskEngineers", "recruiting", "humanresources", "marketing", 
    "gamedev", "webdev", "datascience", "findapath", "GetEmployed", 
    "smallbusiness", "Entrepreneur", "stocks", "investing", "FinancialIndependence",
    "projectmanagement", "ITCareerQuestions", "sysadmin", "netsec", "devops", 
    "ProductManagement", "UXDesign", "graphic_design", "copywriting", "freelance",
    "digitalnomad", "BusinessIntelligence", "analytics", "logistics", "supplychain",
    "realestate", "construction", "manufacturing", "biotech", "labrats", 
    "nursing", "medicine", "teaching", "LawSchool", "accounting", 
    "socialwork", "architecture", "aviation", "journalism", "Screenwriting"
]
# ---------------------

def get_reddit_instance():
    """Initializes and returns the PRAW Reddit instance."""
    return praw.Reddit(
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        user_agent=USER_AGENT,
        check_for_async=False
    )

def scrape_reddit():
    """Scrapes posts from subreddits and saves them to a JSONL file."""
    reddit = get_reddit_instance()
    post_count = 0
    
    print(f"Starting scrape. Will save up to {TOTAL_POST_LIMIT} posts.")
    print(f"Saving data to {OUTPUT_FILE} (this may take a long time)...")
    
    # 'a' (append mode) lets you resume the script if it gets interrupted
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        for sub_name in SUBREDDITS:
            if post_count >= TOTAL_POST_LIMIT:
                print("Reached total post limit. Stopping.")
                break
                
            print(f"\n--- Scraping subreddit: r/{sub_name} ---")
            try:
                subreddit = reddit.subreddit(sub_name)
                # Get the top posts of all time from this sub
                for post in subreddit.top(time_filter="all", limit=POST_LIMIT_PER_SUB):
                    
                    if post_count >= TOTAL_POST_LIMIT:
                        break
                    
                    # We only want text posts, not links or images
                    if post.selftext: 
                        data = {
                            "source": "reddit",
                            "subreddit": sub_name,
                            "text": f"Title: {post.title}\n\nPost: {post.selftext}"
                        }
                        
                        f.write(json.dumps(data) + "\n")
                        post_count += 1
                        
                        if post_count % 100 == 0:
                            print(f"Collected {post_count} posts...")
                    
                    # Be polite to Reddit's API.
                    time.sleep(0.1) 
                        
            except Exception as e:
                print(f"Error scraping r/{sub_name}: {e}. Skipping.")
                time.sleep(1) # Wait a second before trying next sub

    print(f"\n--- Scraping Complete ---")
    print(f"Total posts collected: {post_count}")
    print(f"Data saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    if CLIENT_ID == "YOUR_CLIENT_ID_HERE" or CLIENT_SECRET == "YOUR_CLIENT_SECRET_HERE":
        print("Error: Please fill in your CLIENT_ID and CLIENT_SECRET at the top of the script.")
    else:
        scrape_reddit()