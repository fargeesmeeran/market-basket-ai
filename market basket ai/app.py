from flask import Flask, render_template, request
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import seaborn as sns
import io, base64

app = Flask(__name__)

def plot_to_base64(plt):
    """Helper function to convert matplotlib plot to base64 string"""
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return img_str

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    if 'file' not in request.files or request.files['file'].filename == '':
        return render_template("index.html", result="<p>Please upload a CSV file.</p>")

    file = request.files['file']
    df = pd.read_csv(file)

    # Check columns
    if 'TransactionID' not in df.columns or 'Item' not in df.columns:
        return render_template("index.html", result="<p>Error: CSV must have 'TransactionID' and 'Item' columns.</p>")

    # Pivot basket format
    basket = df.pivot_table(index='TransactionID', columns='Item', aggfunc=len, fill_value=0)

    # Frequent itemsets & association rules
    frequent_items = apriori(basket, min_support=0.02, use_colnames=True)
    rules = association_rules(frequent_items, metric="confidence", min_threshold=0.5)

    result = ""

    # ------------------ 1️⃣ Frequent Itemsets Table ------------------
    frequent_table = frequent_items.sort_values('support', ascending=False).head(10).to_html(classes='table table-striped')
    result += f"<h4>Top 10 Frequent Itemsets</h4>{frequent_table}<br>"

    # ------------------ 2️⃣ Top Rules Bar Chart ------------------
    if len(rules) > 0:
        plt.figure(figsize=(10,6))
        sns.barplot(
            x=rules['confidence'], 
            y=rules['antecedents'].astype(str) + " → " + rules['consequents'].astype(str)
        )
        plt.title("Top Association Rules by Confidence")
        plt.tight_layout()
        bar_chart = plot_to_base64(plt)
        result += f"<h4>Top Rules Chart:</h4><img src='data:image/png;base64,{bar_chart}' width='600'><br>"

        # ------------------ 3️⃣ Lift Heatmap ------------------
        try:
            heatmap_data = rules.pivot(index='antecedents', columns='consequents', values='lift')
            if not heatmap_data.empty:
                plt.figure(figsize=(10,8))
                sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="YlGnBu")
                plt.title("Lift Heatmap of Rules")
                plt.tight_layout()
                heatmap = plot_to_base64(plt)
                result += f"<h4>Lift Heatmap:</h4><img src='data:image/png;base64,{heatmap}' width='600'><br>"
        except:
            pass

        # ------------------ 4️⃣ Support vs Confidence Scatter ------------------
        plt.figure(figsize=(8,6))
        sns.scatterplot(data=rules, x='support', y='confidence', size='lift', legend=False, alpha=0.7)
        plt.xlabel('Support')
        plt.ylabel('Confidence')
        plt.title('Support vs Confidence Scatter Plot')
        scatter = plot_to_base64(plt)
        result += f"<h4>Support vs Confidence Scatter Plot:</h4><img src='data:image/png;base64,{scatter}' width='600'><br>"

    # ------------------ 5️⃣ Top Items Sold ------------------
    top_items = df['Item'].value_counts().head(10)
    plt.figure(figsize=(8,6))
    sns.barplot(x=top_items.values, y=top_items.index, palette='coolwarm')
    plt.title("Top 10 Products Sold")
    plt.tight_layout()
    top_items_chart = plot_to_base64(plt)
    result += f"<h4>Top 10 Products Sold:</h4><img src='data:image/png;base64,{top_items_chart}' width='600'><br>"

    # ------------------ 6️⃣ Transaction Size Distribution ------------------
    basket_size = basket.sum(axis=1)
    plt.figure(figsize=(8,6))
    sns.histplot(basket_size, bins=range(1, basket_size.max()+2), color='purple', kde=False)
    plt.xlabel('Items per Transaction')
    plt.ylabel('Number of Transactions')
    plt.title('Transaction Size Distribution')
    plt.tight_layout()
    size_dist_chart = plot_to_base64(plt)
    result += f"<h4>Transaction Size Distribution:</h4><img src='data:image/png;base64,{size_dist_chart}' width='600'><br>"

    # ------------------ 7️⃣ Business Insights ------------------
    insights = []
    if len(rules) > 0:
        for _, row in rules.iterrows():
            if row['lift'] > 1.2:
                insights.append(f"Bundle {set(row['antecedents'])} with {set(row['consequents'])} for cross-selling opportunities.")
    if insights:
        result += "<h4>Business Insights:</h4><ul>"
        for insight in insights:
            result += f"<li>{insight}</li>"
        result += "</ul>"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)






