import os
from flask import Flask, render_template, request, jsonify
from pypdf import PdfReader
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, template_folder='.')

# Initialize OpenAI client
# Ensure you have OPENAI_API_KEY in your environment variables or .env file

def get_openai_client():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)

def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

@app.route('/')
def index():
    return render_template('website.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'sample1' not in request.files or 'sample2' not in request.files:
        return jsonify({'error': 'Please upload both Sample 1 and Sample 2'}), 400
    
    sample1 = request.files['sample1']
    sample2 = request.files['sample2']
    
    if sample1.filename == '' or sample2.filename == '':
        return jsonify({'error': 'One or both files are missing'}), 400

    try:
        text1 = extract_text_from_pdf(sample1)
        text2 = extract_text_from_pdf(sample2)
        
        prompt = (
            "You are an Expert Data Analyst and Pattern Recognizer. "
            "Your task is to analyze the contents of two provided PDF samples (Sample 1 and Sample 2). "
            "These samples represent past data, papers, or occurrences.\n\n"
            
            "--- OBJECTIVES ---\n"
            "1. Analyze the topics, themes, and types of questions/data appearing in Sample 1 and Sample 2.\n"
            "2. Identify the pattern or frequency of certain topics/questions across these samples.\n"
            "3. PREDICT THE FUTURE: Based on the identified patterns, predict what topics, questions, or data values are most likely to appear in the 'next' iteration (Future Result).\n"
            
            "--- REQUIRED OUTPUT FORMAT (HTML) ---\n"
            "Do not use markdown code blocks. Return raw HTML suitable for embedding in a div.\n"
            "Use the following structure:\n"
            "<div class='analysis-section'>\n"
            "  <h2 style='color: #38bdf8; border-bottom: 2px solid #334155; padding-bottom: 10px;'>📊 Analysed Topics & Patterns</h2>\n"
            "  <p>(Detailed analysis of common themes, frequent topics, and data patterns found in the samples.)</p>\n"
            "</div>\n\n"
            "<div class='prediction-section' style='margin-top: 30px;'>\n"
            "  <h2 style='color: #10b981; border-bottom: 2px solid #334155; padding-bottom: 10px;'>🔮 Predicted Questions & Future Topics</h2>\n"
            "  <p>(Based on the analysis, here are the questions/topics most likely to appear next.)</p>\n"
            "  <ul>\n"
            "    <li><strong>(Topic Name)</strong>: (Reasoning)</li>\n"
            "    ...etc\n"
            "  </ul>\n"
            "</div>\n\n"

            "--- SAMPLE 1 DATA ---\n"
            f"{text1[:10000]}\n\n"
            
            "--- SAMPLE 2 DATA ---\n"
            f"{text2[:10000]}\n\n"
        )

        client = get_openai_client()
        if not client:
             return jsonify({'error': 'OPENAI_API_KEY not found. Please set it in .env file.'}), 500

        response = client.chat.completions.create(
            model="gpt-4o", # Or gpt-3.5-turbo if preferred
            messages=[
                {"role": "system", "content": "You are a helpful assistant for quality control."},
                {"role": "user", "content": prompt}
            ]
        )
        
        result = response.choices[0].message.content
        return jsonify({'result': result})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
