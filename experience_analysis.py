import pandas as pd
import matplotlib.pyplot as plt

# Load Data
# Row 0: Headers
# Row 1: Question Text (skip)
# Row 2: Metadata (skip)
# Row 3+: Data
print("Loading data...")
df = pd.read_csv('Alternative CPA Pathways Survey_December 31, 2025_09.45.csv', header=0, skiprows=[1, 2])

# Identify Columns by Index
# Q6: Overall perception (Index 53)
# Q23: Work Experience (Index 69)
# Q16: Student Status (Index 57)
# Q65: Age (Index 62)

# Verify indices by checking column names (optional, but good for debugging)
col_perception = df.columns[53]
col_experience = df.columns[69]
col_student_status = df.columns[57]
col_age = df.columns[62]

print(f"Perception Column: {col_perception}")
print(f"Experience Column: {col_experience}")
print(f"Student Status Column: {col_student_status}")
print(f"Age Column: {col_age}")

# Create a clean DataFrame with necessary columns
clean_df = df.iloc[:, [53, 69, 57, 62]].copy()
clean_df.columns = ['Perception', 'Experience', 'StudentStatus', 'Age']

# Sentiment Mapping
sentiment_map = {
    'Very Positive': 5,
    'Somewhat Positive': 4,
    'Neutral': 3,
    'Somewhat Negative': 2,
    'Very Negative': 1
}
clean_df['Perception_Score'] = clean_df['Perception'].map(sentiment_map)

# --- Analysis 1: Experience Grouping ---
print("\nPerforming Experience Analysis...")

# Convert Experience to numeric, coercion errors become NaN
clean_df['Experience_Num'] = pd.to_numeric(clean_df['Experience'], errors='coerce')

# Define Groups
def get_experience_group(years):
    if pd.isna(years):
        return None
    if years == 0:
        return 'Straight from Undergrad'
    if years >= 1:
        return 'Significant Experience'
    return None # Should not happen if years are non-negative integers

clean_df['Experience_Group'] = clean_df['Experience_Num'].apply(get_experience_group)

# Filter for valid Perception and Experience Group
exp_df = clean_df.dropna(subset=['Perception_Score', 'Experience_Group'])

# Calculate stats
exp_stats = exp_df.groupby('Experience_Group')['Perception_Score'].agg(['count', 'mean']).reset_index()
exp_stats.columns = ['Group', 'Count', 'Mean_Score']


# --- Analysis 2: Student Segment Analysis ---
print("Performing Student Segment Analysis...")

# Convert Age to numeric
clean_df['Age_Num'] = pd.to_numeric(clean_df['Age'], errors='coerce')

# Define Groups
def get_student_segment(row):
    status = row['StudentStatus']
    age = row['Age_Num']

    # Non-traditional: Part-time OR Age > 25
    if status == 'Part-time':
        return 'Non-traditional Students'
    if pd.notna(age) and age > 25:
        return 'Non-traditional Students'

    # Traditional: Full-time AND Age <= 25
    # (Note: If status is Full-time and Age is missing, we can't be sure it's <= 25, so we exclude)
    if status == 'Full-time' and pd.notna(age) and age <= 25:
        return 'Traditional Students'

    return None # Indeterminate

clean_df['Student_Segment'] = clean_df.apply(get_student_segment, axis=1)

# Filter for valid Perception and Student Segment
seg_df = clean_df.dropna(subset=['Perception_Score', 'Student_Segment'])

# Calculate stats
seg_stats = seg_df.groupby('Student_Segment')['Perception_Score'].agg(['count', 'mean']).reset_index()
seg_stats.columns = ['Group', 'Count', 'Mean_Score']

# --- Combine and Output ---
print("Generating Output...")

# Combine summaries
final_summary = pd.concat([exp_stats, seg_stats], ignore_index=True)

# Save CSV
print("Saving pathway_sentiment_summary.csv...")
final_summary.to_csv('pathway_sentiment_summary.csv', index=False)
print(final_summary)

# Generate Visualization
print("Generating perception_by_experience.png...")
plt.figure(figsize=(10, 6))
bars = plt.bar(final_summary['Group'], final_summary['Mean_Score'], color=['skyblue', 'steelblue', 'lightgreen', 'forestgreen'])
plt.title('Average Perception of Alternative CPA Pathway by Student Segment')
plt.xlabel('Student Segment')
plt.ylabel('Mean Perception Score (1-5)')
plt.ylim(1, 5) # Scale from 1 to 5
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}',
             ha='center', va='bottom')

plt.tight_layout()
plt.savefig('perception_by_experience.png')
print("Done.")
