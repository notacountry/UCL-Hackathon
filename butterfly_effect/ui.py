from flask import Flask, request, jsonify, send_from_directory
import threading
import time
import json
from pathlib import Path

app = Flask(__name__)

# Repo root
ROOT = Path(__file__).resolve().parent.parent
JSON_DIR = ROOT / "butterfly_effect" / "json_dump"
JSON_DIR.mkdir(parents=True, exist_ok=True)


def run_pipeline_background(prompt: str, importance: str, iterations: int = 5):
    """Helper that imports and runs the pipeline in this process thread."""
    try:
        from butterfly_effect.pipeline import pipeline
        pipeline(prompt, importance, iterations=iterations)
    except Exception as e:
        # write error to status
        status_path = JSON_DIR / "ui_status.json"
        try:
            with open(status_path, "w", encoding="utf-8") as fh:
                json.dump({"status": "error", "error": str(e)}, fh, indent=2)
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
    body { font-family: Arial, sans-serif; margin: 20px; background: #ffffff; color: #111; }
    #progress { width: 100%; background: #eee; height: 20px; border-radius: 4px; }
    #bar { height: 100%; width: 0%; background: #4caf50; border-radius: 4px; }
    .box { border: 1px solid #ddd; padding: 10px; margin-top: 10px; background: #fff; }
    pre { white-space: pre-wrap; }
    details { margin-left: 12px; }
    summary { cursor: pointer; }
  </style>
</head>
<body>
  <h2>Butterfly Effect - Local UI</h2>
  <form id="runForm">
    <label>Prompt:<br><textarea id="prompt" rows="3" cols="80">You are a fish considering whether to eat a worm on a hook.</textarea></label><br>
    <label>Importance:<br><input id="importance" type="text" size="80" value="Focus on response variability and safety wording"></label><br>
    <label>Iterations: <input id="iterations" type="number" value="5" min="1" max="20"></label>
    <button type="submit">Start</button>
  </form>

  <div class="box">
    <strong>Progress</strong>
    <div id="progress"><div id="bar"></div></div>
    <div id="status_line">Idle</div>
  </div>

  <div class="box">
    <strong>Latest Prompts / Responses</strong>
    <div id="prompts">(none yet)</div>
  </div>

  <div class="box">
    <strong>Explain History (latest)</strong>
    <div id="explain">(none yet)</div>
  </div>

  <div class="box">
    <strong>Summariser Summary</strong>
    <div id="summary">(none yet)</div>
  </div>

  <script>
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
          statusLine.textContent = 'Completed';
          document.getElementById('bar').style.width = '100%';
          // fetch summariser
          fetch('/summary').then(r=>r.json()).then(js=>{
            document.getElementById('summary').innerHTML = renderJSON(js);
          }).catch(()=>{});
        } else if(j.status === 'error'){
          statusLine.textContent = 'Error: ' + (j.error || '');
        } else {
          statusLine.textContent = 'Idle';
        }

        // if prompts available, fetch them
        if(j.latest_prompts_path){
          fetch('/prompts').then(r=>r.json()).then(js=>{
            document.getElementById('prompts').innerHTML = renderJSON(js);
          }).catch(()=>{});
        }

        // explain history
        fetch('/explain_history').then(r=>r.json()).then(js=>{
          document.getElementById('explain').innerHTML = renderJSON(js);
        }).catch(()=>{});

      }catch(e){ console.log(e) }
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


if __name__ == '__main__':
    print('Starting UI on http://127.0.0.1:5000')
    app.run(host='127.0.0.1', port=5000, debug=True)
