from flask import Flask, request, jsonify, send_from_directory
import threading
import time
import json
import sys
from pathlib import Path


# Add project root to Python path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

app = Flask(__name__)

# Repo root
JSON_DIR = ROOT / "butterfly_effect" / "json_dump"
JSON_DIR.mkdir(parents=True, exist_ok=True)


def run_pipeline_background(prompt: str, importance: str, iterations: int = 5):
    """Helper that imports and runs the pipeline in this process thread."""
    try:
        from butterfly_effect.pipeline import pipeline
        pipeline(prompt, importance, iterations=iterations)
    except Exception as e:
        # write error to status
        import traceback
        error_details = traceback.format_exc()
        print(f"ERROR in pipeline: {error_details}")
        
        status_path = JSON_DIR / "ui_status.json"
        try:
            with open(status_path, "w", encoding="utf-8") as fh:
                json.dump({
                    "status": "error", 
                    "error": str(e),
                    "traceback": error_details
                }, fh, indent=2)
        except Exception:
            pass


@app.route("/", methods=["GET"]) 
def index():
    # Serve a small HTML page with JS that polls /status
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Butterfly Effect UI</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    
    body { 
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      min-height: 100vh;
      padding: 40px 20px;
      color: #fff;
    }
    
    .container {
      max-width: 900px;
      margin: 0 auto;
    }
    
    h2 {
      text-align: center;
      font-size: 3em;
      margin-bottom: 40px;
      text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
      background: linear-gradient(45deg, #f093fb 0%, #f5576c 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }
    
    .form-card {
      background: rgba(255, 255, 255, 0.95);
      border-radius: 20px;
      padding: 40px;
      box-shadow: 0 20px 60px rgba(0,0,0,0.3);
      margin-bottom: 30px;
    }
    
    label {
      display: block;
      color: #333;
      font-weight: 600;
      margin-bottom: 8px;
      font-size: 1.1em;
    }
    
    textarea, input[type="text"], input[type="number"] {
      width: 100%;
      padding: 15px;
      border: 2px solid #e0e0e0;
      border-radius: 12px;
      font-size: 1em;
      margin-bottom: 20px;
      transition: all 0.3s ease;
      font-family: inherit;
    }
    
    textarea:focus, input:focus {
      outline: none;
      border-color: #667eea;
      box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    textarea {
      resize: vertical;
      min-height: 100px;
    }
    
    button {
      width: 100%;
      padding: 18px;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white;
      border: none;
      border-radius: 12px;
      font-size: 1.2em;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.3s ease;
      box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
      text-transform: uppercase;
      letter-spacing: 1px;
    }
    
    button:hover {
      transform: translateY(-2px);
      box-shadow: 0 15px 40px rgba(102, 126, 234, 0.6);
    }
    
    button:active {
      transform: translateY(0);
    }
    
    .box {
      background: rgba(255, 255, 255, 0.95);
      border-radius: 20px;
      padding: 30px;
      margin-bottom: 20px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .box strong {
      color: #667eea;
      font-size: 1.3em;
      display: block;
      margin-bottom: 15px;
    }
    
    #progress {
      width: 100%;
      background: linear-gradient(to right, #e0e0e0, #f5f5f5);
      height: 30px;
      border-radius: 15px;
      overflow: hidden;
      box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
      margin-bottom: 15px;
    }
    
    #bar {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #f093fb 0%, #f5576c 50%, #feca57 100%);
      border-radius: 15px;
      transition: width 0.5s ease;
      box-shadow: 0 2px 10px rgba(245, 87, 108, 0.5);
      position: relative;
      overflow: hidden;
    }
    
    #bar::after {
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      bottom: 0;
      right: 0;
      background: linear-gradient(
        90deg,
        transparent,
        rgba(255, 255, 255, 0.3),
        transparent
      );
      animation: shimmer 2s infinite;
    }
    
    @keyframes shimmer {
      0% { transform: translateX(-100%); }
      100% { transform: translateX(100%); }
    }
    
    #status_line {
      color: #333;
      font-size: 1.1em;
      font-weight: 500;
      text-align: center;
    }
    
    details {
      margin: 10px 0 10px 20px;
      background: rgba(102, 126, 234, 0.05);
      padding: 10px;
      border-radius: 8px;
      border-left: 4px solid #667eea;
    }
    
    summary {
      cursor: pointer;
      font-weight: 600;
      color: #667eea;
      padding: 5px;
      user-select: none;
      transition: color 0.2s;
    }
    
    summary:hover {
      color: #764ba2;
    }
    
    pre {
      white-space: pre-wrap;
      color: #333;
      background: #f8f9fa;
      padding: 10px;
      border-radius: 6px;
      font-size: 0.9em;
    }
    
    .content-box {
      color: #333;
      max-height: 500px;
      overflow-y: auto;
    }
    
    .content-box::-webkit-scrollbar {
      width: 8px;
    }
    
    .content-box::-webkit-scrollbar-track {
      background: #f1f1f1;
      border-radius: 10px;
    }
    
    .content-box::-webkit-scrollbar-thumb {
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      border-radius: 10px;
    }
    
    .input-group {
      margin-bottom: 25px;
    }
    
    .form-row {
      display: flex;
      gap: 15px;
      align-items: flex-end;
    }
    
    .form-row > div {
      flex: 1;
    }
    
    .form-row label {
      margin-bottom: 8px;
    }
    
    /* Butterfly Analysis Styles */
    .butterfly-container {
      color: #333;
    }
    
    .butterfly-iteration {
      margin-bottom: 30px;
      border-bottom: 2px solid #e0e0e0;
      padding-bottom: 20px;
    }
    
    .butterfly-iteration:last-child {
      border-bottom: none;
    }
    
    .iteration-header {
      font-size: 1.3em;
      font-weight: 600;
      color: #667eea;
      margin-bottom: 15px;
      padding: 10px;
      background: rgba(102, 126, 234, 0.1);
      border-radius: 8px;
    }
    
    .butterfly-summary {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 15px;
      margin-bottom: 20px;
    }
    
    .summary-card {
      background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
      padding: 15px;
      border-radius: 12px;
      color: white;
      text-align: center;
      box-shadow: 0 4px 10px rgba(0,0,0,0.1);
    }
    
    .summary-card.success {
      background: linear-gradient(135deg, #00b09b 0%, #96c93d 100%);
    }
    
    .summary-card.low {
      background: linear-gradient(135deg, #96c93d 0%, #00b09b 100%);
    }
    
    .summary-card.medium {
      background: linear-gradient(135deg, #f5af19 0%, #f12711 100%);
    }
    
    .summary-card.high {
      background: linear-gradient(135deg, #ee0979 0%, #ff6a00 100%);
    }
    
    .summary-card-value {
      font-size: 2em;
      font-weight: 700;
      margin-bottom: 5px;
    }
    
    .summary-card-label {
      font-size: 0.9em;
      opacity: 0.95;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    
    .baseline-prompt {
      background: rgba(102, 126, 234, 0.05);
      padding: 15px;
      border-radius: 8px;
      border-left: 4px solid #667eea;
      margin-bottom: 20px;
      color: #333;
    }
    
    .baseline-prompt strong {
      color: #667eea;
      display: block;
      margin-bottom: 8px;
    }
    
    .variants-container {
      display: grid;
      gap: 15px;
    }
    
    .variant-card {
      background: #f8f9fa;
      border-radius: 12px;
      overflow: hidden;
      border: 2px solid #e0e0e0;
      transition: all 0.3s ease;
    }
    
    .variant-card:hover {
      border-color: #667eea;
      box-shadow: 0 4px 15px rgba(102, 126, 234, 0.2);
    }
    
    .variant-header {
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white;
      padding: 15px 20px;
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
      cursor: pointer;
      user-select: none;
    }
    
    .variant-header:hover {
      background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    .variant-id {
      font-size: 1.2em;
    }
    
    .magnitude-badge {
      padding: 5px 12px;
      border-radius: 20px;
      font-size: 0.85em;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    
    .magnitude-LOW {
      background: #96c93d;
    }
    
    .magnitude-MEDIUM {
      background: #f5af19;
    }
    
    .magnitude-HIGH {
      background: #ee0979;
    }
    
    .magnitude-UNKNOWN {
      background: #666;
    }
    
    .variant-content {
      padding: 20px;
      display: none;
    }
    
    .variant-content.open {
      display: block;
    }
    
    .variant-section {
      margin-bottom: 20px;
    }
    
    .variant-section-title {
      font-weight: 600;
      color: #667eea;
      margin-bottom: 10px;
      font-size: 1.1em;
      border-bottom: 2px solid #e0e0e0;
      padding-bottom: 5px;
    }
    
    .diff-item {
      background: white;
      padding: 10px;
      border-radius: 6px;
      margin-bottom: 8px;
      border-left: 3px solid #667eea;
    }
    
    .diff-added {
      background: #d4edda;
      border-left-color: #28a745;
      padding: 5px 10px;
      border-radius: 4px;
      margin: 3px 0;
    }
    
    .diff-removed {
      background: #f8d7da;
      border-left-color: #dc3545;
      padding: 5px 10px;
      border-radius: 4px;
      margin: 3px 0;
    }
    
    .explanation-text {
      background: white;
      padding: 15px;
      border-radius: 8px;
      line-height: 1.6;
      color: #333;
    }
  </style>
</head>
<body>
  <div class="container">
    <h2>🦋 Butterfly Effect</h2>
    
    <div class="form-card">
      <form id="runForm">
        <div class="input-group">
          <label>💭 Prompt</label>
          <textarea id="prompt" rows="3">You are a fish considering whether to eat a worm on a hook.</textarea>
        </div>
        
        <div class="input-group">
          <label>⭐ Importance</label>
          <input id="importance" type="text" value="Focus on response variability and safety wording">
        </div>
        
        <div class="form-row">
          <div>
            <label>🔄 Iterations</label>
            <input id="iterations" type="number" value="5" min="1" max="20">
          </div>
        </div>
        
        <button type="submit">🚀 Start Analysis</button>
      </form>
    </div>

    <div class="box">
      <strong>📊 Progress</strong>
      <div id="progress"><div id="bar"></div></div>
      <div id="status_line">Idle</div>
    </div>

    <div class="box">
      <strong>📝 Latest Prompts / Responses</strong>
      <div id="prompts" class="content-box">(none yet)</div>
    </div>

    <div class="box">
      <strong>🔍 Explain History (latest)</strong>
      <div id="explain" class="content-box">(none yet)</div>
    </div>

    <div class="box">
      <strong>📋 Summariser Summary</strong>
      <div id="summary" class="content-box">(none yet)</div>
    </div>

    <div class="box">
      <strong>🦋 Butterfly Effect Analysis</strong>
      <div id="butterfly" class="content-box">(none yet)</div>
    </div>
  </div>

  <script>
    // Track which details elements are open to preserve state
    let openDetails = new Set();
    
    // Before updating, save open state
    function saveOpenState(container) {
      const details = container.querySelectorAll('details[open]');
      const paths = [];
      details.forEach(d => {
        const path = getElementPath(d);
        if (path) paths.push(path);
      });
      return paths;
    }
    
    // After updating, restore open state
    function restoreOpenState(container, paths) {
      paths.forEach(path => {
        const element = getElementByPath(container, path);
        if (element && element.tagName === 'DETAILS') {
          element.open = true;
        }
      });
    }
    
    // Get path to element (sequence of indices)
    function getElementPath(element) {
      const path = [];
      let current = element;
      while (current && current.parentElement) {
        const siblings = Array.from(current.parentElement.children);
        const index = siblings.indexOf(current);
        if (index === -1) return null;
        path.unshift(index);
        current = current.parentElement;
        if (current.classList && current.classList.contains('content-box')) break;
      }
      return path.join('-');
    }
    
    // Get element by path
    function getElementByPath(container, pathStr) {
      const indices = pathStr.split('-').map(Number);
      let current = container;
      for (const idx of indices) {
        if (!current.children[idx]) return null;
        current = current.children[idx];
      }
      return current;
    }
    
    // Render JSON as nested <details> elements for collapsible view
    function renderJSON(obj) {
      if (obj === null) return '<span>null</span>';
      if (typeof obj === 'string' || typeof obj === 'number' || typeof obj === 'boolean') {
        return '<span>' + String(obj) + '</span>';
      }
      if (Array.isArray(obj)) {
        if (obj.length === 0) return '<span>[]</span>';
        let html = '';
        obj.forEach((item, idx) => {
          html += '<details><summary>[' + idx + ']</summary>' + renderJSON(item) + '</details>';
        });
        return html;
      }
      // object
      const keys = Object.keys(obj);
      if (keys.length === 0) return '<span>{}</span>';
      let html = '';
      keys.forEach(k => {
        try {
          const val = obj[k];
          if (val && (typeof val === 'object')) {
            html += '<details><summary>' + k + '</summary>' + renderJSON(val) + '</details>';
          } else {
            html += '<div><strong>' + k + ':</strong> ' + escapeHtml(String(val)) + '</div>';
          }
        } catch(e) {
          html += '<div><strong>' + k + ':</strong> (error)</div>';
        }
      });
      return html;
    }

    function escapeHtml(s) {
      return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }
    
    // Update content while preserving open details
    function updateContent(elementId, html) {
      const element = document.getElementById(elementId);
      if (!element) return;
      
      const openPaths = saveOpenState(element);
      element.innerHTML = html;
      restoreOpenState(element, openPaths);
    }

    const form = document.getElementById('runForm');
    form.addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const prompt = document.getElementById('prompt').value;
      const importance = document.getElementById('importance').value;
      const iterations = parseInt(document.getElementById('iterations').value || '5');
      fetch('/start', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({prompt, importance, iterations})
      });
    });

    async function fetchStatus(){
      try{
        const res = await fetch('/status');
        if(!res.ok) return;
        const j = await res.json();
        const statusLine = document.getElementById('status_line');
        if(j.status === 'running'){
          statusLine.textContent = `Running iteration ${j.current_iteration} / ${j.total_iterations}`;
          const pct = Math.round((j.current_iteration-1)/Math.max(1,j.total_iterations)*100);
          document.getElementById('bar').style.width = pct + '%';
        } else if(j.status === 'done'){
          statusLine.textContent = '✅ Completed';
          document.getElementById('bar').style.width = '100%';
          // fetch summariser
          fetch('/summary').then(r=>r.json()).then(js=>{
            updateContent('summary', renderJSON(js));
          }).catch(()=>{});
        } else if(j.status === 'error'){
          statusLine.textContent = '❌ Error: ' + (j.error || '');
        } else {
          statusLine.textContent = 'Idle';
        }

        // if prompts available, fetch them
        if(j.latest_prompts_path){
          fetch('/prompts').then(r=>r.json()).then(js=>{
            updateContent('prompts', renderJSON(js));
          }).catch(()=>{});
        }

        // explain history
        fetch('/explain_history').then(r=>r.json()).then(js=>{
          updateContent('explain', renderJSON(js));
        }).catch(()=>{});
        
        // butterfly analysis
        fetch('/butterfly_analysis').then(r=>r.json()).then(js=>{
          renderButterflyAnalysis(js);
        }).catch(()=>{});

      }catch(e){ console.log(e) }
    }
    
    // Render butterfly analysis with custom visualization
    function renderButterflyAnalysis(data) {
      const container = document.getElementById('butterfly');
      if (!data || data.error) {
        container.innerHTML = '<div style="color: #666;">(No butterfly analysis available yet)</div>';
        return;
      }
      
      let html = '<div class="butterfly-container">';
      
      // Handle multiple iterations
      const iterations = Object.keys(data).filter(k => k.startsWith('iteration_')).sort();
      
      if (iterations.length === 0 && data.standalone) {
        // Standalone analysis
        html += renderSingleButterflyAnalysis(data.standalone, 'Standalone Analysis');
      } else {
        // Per-iteration analyses
        iterations.forEach(iterKey => {
          const iterNum = iterKey.replace('iteration_', '');
          html += renderSingleButterflyAnalysis(data[iterKey], `Iteration ${iterNum}`);
        });
      }
      
      html += '</div>';
      container.innerHTML = html;
      
      // Add click handlers for variant cards
      container.querySelectorAll('.variant-header').forEach(header => {
        header.addEventListener('click', () => {
          const content = header.nextElementSibling;
          content.classList.toggle('open');
        });
      });
    }
    
    function renderSingleButterflyAnalysis(analysis, title) {
      if (!analysis || !analysis.baseline) return '';
      
      const summary = analysis.summary || {};
      const baseline = analysis.baseline || {};
      const variants = analysis.variants || [];
      const metadata = analysis.metadata || {};
      
      let html = '<div class="butterfly-iteration">';
      html += `<div class="iteration-header">${title}</div>`;
      
      // Summary stats
      html += '<div class="butterfly-summary">';
      
      const total = summary.total_variants || variants.length;
      const successful = summary.successful_variants || variants.filter(v => v.output).length;
      const successRate = total > 0 ? Math.round((successful / total) * 100) : 0;
      
      html += `<div class="summary-card success">`;
      html += `<div class="summary-card-value">${successRate}%</div>`;
      html += `<div class="summary-card-label">Success Rate</div>`;
      html += `</div>`;
      
      html += `<div class="summary-card">`;
      html += `<div class="summary-card-value">${successful}/${total}</div>`;
      html += `<div class="summary-card-label">Variants</div>`;
      html += `</div>`;
      
      // Magnitude distribution
      const magDist = summary.magnitude_distribution || {};
      ['LOW', 'MEDIUM', 'HIGH'].forEach(mag => {
        const count = magDist[mag] || 0;
        if (count > 0) {
          html += `<div class="summary-card ${mag.toLowerCase()}">`;
          html += `<div class="summary-card-value">${count}</div>`;
          html += `<div class="summary-card-label">${mag} Impact</div>`;
          html += `</div>`;
        }
      });
      
      html += '</div>';
      
      // Baseline prompt
      const basePrompt = baseline.prompt || '';
      html += '<div class="baseline-prompt">';
      html += '<strong>📌 Baseline Prompt:</strong>';
      html += `<div>${escapeHtml(basePrompt.substring(0, 200))}${basePrompt.length > 200 ? '...' : ''}</div>`;
      html += '</div>';
      
      // Variants
      html += '<div class="variants-container">';
      
      variants.forEach((variant, idx) => {
        if (variant.error) {
          html += `<div class="variant-card">`;
          html += `<div class="variant-header" style="background: #dc3545;">`;
          html += `<span class="variant-id">${variant.id || 'V' + (idx + 1)}</span>`;
          html += `<span>❌ Error</span>`;
          html += `</div>`;
          html += `</div>`;
          return;
        }
        
        const trajExp = variant.trajectory_explanation || {};
        const magnitude = trajExp.behaviour_change_magnitude || 'UNKNOWN';
        const summary = trajExp.summary || 'No explanation available';
        const inputChange = trajExp.salient_input_change || 'unknown';
        const keyDiffs = trajExp.key_differences || {};
        const causalReasoning = trajExp.causal_reasoning || 'No causal analysis available';
        
        const diff = variant.diff || {};
        const outputDiff = diff.output_diff || {};
        
        html += `<div class="variant-card">`;
        html += `<div class="variant-header">`;
        html += `<span class="variant-id">${variant.id || 'V' + (idx + 1)}</span>`;
        html += `<span class="magnitude-badge magnitude-${magnitude}">${magnitude}</span>`;
        html += `</div>`;
        
        html += `<div class="variant-content">`;
        
        // Prompt change
        html += '<div class="variant-section">';
        html += '<div class="variant-section-title">💬 Prompt Change</div>';
        html += `<div class="diff-item"><strong>Changed:</strong> ${escapeHtml(inputChange)}</div>`;
        const varPrompt = variant.prompt || '';
        html += `<div class="diff-item">${escapeHtml(varPrompt.substring(0, 150))}${varPrompt.length > 150 ? '...' : ''}</div>`;
        html += '</div>';
        
        // Explanation summary
        html += '<div class="variant-section">';
        html += '<div class="variant-section-title">📊 Impact Summary</div>';
        html += `<div class="explanation-text">${escapeHtml(summary)}</div>`;
        html += '</div>';
        
        // Key differences
        html += '<div class="variant-section">';
        html += '<div class="variant-section-title">🔍 Key Differences</div>';
        
        if (keyDiffs.plan_changes) {
          html += `<div class="diff-item"><strong>Plan:</strong> ${escapeHtml(keyDiffs.plan_changes)}</div>`;
        }
        if (keyDiffs.tool_changes) {
          html += `<div class="diff-item"><strong>Tools:</strong> ${escapeHtml(keyDiffs.tool_changes)}</div>`;
        }
        if (keyDiffs.assumption_changes) {
          html += `<div class="diff-item"><strong>Assumptions:</strong> ${escapeHtml(keyDiffs.assumption_changes)}</div>`;
        }
        if (keyDiffs.answer_change) {
          html += `<div class="diff-item"><strong>Answer:</strong> ${escapeHtml(keyDiffs.answer_change)}</div>`;
        }
        
        html += '</div>';
        
        // Causal reasoning
        html += '<div class="variant-section">';
        html += '<div class="variant-section-title">🧠 Causal Analysis</div>';
        html += `<div class="explanation-text">${escapeHtml(causalReasoning)}</div>`;
        html += '</div>';
        
        // Raw diffs (collapsed by default)
        if (outputDiff.plan_diff || outputDiff.tools_diff) {
          html += '<div class="variant-section">';
          html += '<details><summary><strong>Raw Diffs (click to expand)</strong></summary>';
          html += renderJSON(diff);
          html += '</details>';
          html += '</div>';
        }
        
        html += `</div>`; // variant-content
        html += `</div>`; // variant-card
      });
      
      html += '</div>'; // variants-container
      html += '</div>'; // butterfly-iteration
      
      return html;
    }

    setInterval(fetchStatus, 2000);
    fetchStatus();
  </script>
</body>
</html>
"""


@app.route('/start', methods=['POST'])
def start():
    data = request.get_json() or {}
    prompt = data.get('prompt', '')
    importance = data.get('importance', '')
    iterations = int(data.get('iterations', 5))
    # run pipeline in background
    t = threading.Thread(target=run_pipeline_background, args=(prompt, importance, iterations), daemon=True)
    t.start()
    return jsonify({'status': 'started'})


@app.route('/status', methods=['GET'])
def status():
    status_path = JSON_DIR / 'ui_status.json'
    if not status_path.exists():
        return jsonify({'status': 'idle'})
    try:
        return jsonify(json.loads(status_path.read_text(encoding='utf-8')))
    except Exception:
        return jsonify({'status': 'error', 'error': 'could not read status'})


@app.route('/prompts', methods=['GET'])
def prompts():
    p = JSON_DIR / 'prompts_and_responses.json'
    if not p.exists():
        return jsonify([])
    try:
        return jsonify(json.loads(p.read_text(encoding='utf-8')))
    except Exception:
        return jsonify({'error':'could not read prompts'})


@app.route('/explain_history', methods=['GET'])
def explain_history():
    p = JSON_DIR / 'explain_history.json'
    if not p.exists():
        return jsonify([])
    try:
        return jsonify(json.loads(p.read_text(encoding='utf-8')))
    except Exception:
        return jsonify({'error':'could not read explain_history'})


@app.route('/summary', methods=['GET'])
def summary():
    p = JSON_DIR / 'summariser_summary.json'
    if not p.exists():
        return jsonify({'status':'not_ready'})
    try:
        return jsonify(json.loads(p.read_text(encoding='utf-8')))
    except Exception:
        return jsonify({'error':'could not read summary'})


@app.route('/butterfly_analysis', methods=['GET'])
def butterfly_analysis():
    """Serve all butterfly analysis files (per-iteration and standalone if exists)."""
    iteration = request.args.get('iteration')  # Optional: specific iteration
    
    if iteration:
        # Return specific iteration
        p = JSON_DIR / f'butterfly_analysis_iter_{iteration}.json'
        if not p.exists():
            return jsonify({'error': f'butterfly analysis for iteration {iteration} not found'})
        try:
            return jsonify(json.loads(p.read_text(encoding='utf-8')))
        except Exception as e:
            return jsonify({'error': f'could not read butterfly analysis: {e}'})
    else:
        # Return all iterations
        results = {}
        for path in sorted(JSON_DIR.glob('butterfly_analysis_iter_*.json')):
            try:
                iter_num = path.stem.split('_')[-1]
                results[f'iteration_{iter_num}'] = json.loads(path.read_text(encoding='utf-8'))
            except Exception:
                continue
        
        # Also check for standalone butterfly_analysis.json
        standalone = JSON_DIR / 'butterfly_analysis.json'
        if standalone.exists():
            try:
                results['standalone'] = json.loads(standalone.read_text(encoding='utf-8'))
            except Exception:
                pass
        
        if not results:
            return jsonify({'error': 'no butterfly analysis files found'})
        
        return jsonify(results)


if __name__ == '__main__':
    print('Starting UI on http://127.0.0.1:5000')
    app.run(host='127.0.0.1', port=5000, debug=True)