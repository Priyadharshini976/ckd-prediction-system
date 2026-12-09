const $ = (id) => document.getElementById(id);
const SAMPLES = {
  ckd: {age:62,bp:80,htn:"yes",dm:"yes",cad:"no",appet:"poor",pe:"yes",ane:"yes",sg:1.010,al:4,su:2,rbc:"abnormal",pc:"abnormal",pcc:"present",ba:"notpresent",bgr:220,bu:80,sc:5.2,sod:128,pot:5.4,hemo:8.5,pcv:25,wc:11000,rc:3.2},
  healthy: {age:35,bp:70,htn:"no",dm:"no",cad:"no",appet:"good",pe:"no",ane:"no",sg:1.020,al:0,su:0,rbc:"normal",pc:"normal",pcc:"notpresent",ba:"notpresent",bgr:95,bu:22,sc:0.9,sod:140,pot:4.4,hemo:15,pcv:46,wc:7800,rc:5.2},
};
let schema = [];

async function api(path, options) {
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

function buildForm() {
  const groups = [...new Set(schema.map((f) => f.group))];
  $("fields").innerHTML = "";
  for (const g of groups) {
    const fs = document.createElement("fieldset");
    const lg = document.createElement("legend");
    lg.textContent = g;
    const grid = document.createElement("div");
    grid.className = "grid";
    for (const f of schema.filter((x) => x.group === g)) {
      const label = document.createElement("label");
      label.textContent = f.label + (f.unit ? ` (${f.unit})` : "");
      let input;
      if (f.type === "select") {
        input = document.createElement("select");
        input.innerHTML = '<option value="">— unknown —</option>';
        for (const o of f.options) {
          const opt = document.createElement("option");
          opt.value = o; opt.textContent = o;
          input.appendChild(opt);
        }
      } else {
        input = document.createElement("input");
        input.type = "number"; input.step = "any";
        if (f.min != null) input.min = f.min;
        if (f.max != null) input.max = f.max;
      }
      input.name = f.name;
      label.appendChild(input);
      grid.appendChild(label);
    }
    fs.append(lg, grid);
    $("fields").appendChild(fs);
  }
}

function fill(sample) {
  for (const f of schema) $("form").elements[f.name].value = sample[f.name] ?? "";
  $("result").hidden = true; $("error").hidden = true;
}

function showResult(r) {
  const pct = (r.probability * 100).toFixed(1);
  const color = {Low: "var(--low)", Moderate: "var(--mod)", High: "var(--high)"}[r.risk_level];
  $("gaugeFill").style.width = pct + "%";
  $("gaugeFill").style.background = color;
  $("resLevel").textContent = `${r.risk_level} risk: ${pct}% chance of CKD`;
  $("resLevel").style.color = color;
  $("resText").textContent = `Model prediction: ${r.prediction}. Based on ${r.fields_used} of ${schema.length} fields.` +
    (r.risk_level !== "Low" ? " Further clinical testing is recommended." : "");
  $("factors").innerHTML = "";
  for (const f of r.top_factors) {
    const li = document.createElement("li");
    li.textContent = `${f.feature} ${f.effect}`;
    $("factors").appendChild(li);
  }
  $("result").hidden = false;
}

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("error").hidden = true;
  const body = {};
  for (const f of schema) body[f.name] = $("form").elements[f.name].value;
  $("submitBtn").disabled = true;
  try {
    showResult(await api("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)}));
  } catch (err) {
    $("result").hidden = true;
    $("error").textContent = err.message; $("error").hidden = false;
  } finally { $("submitBtn").disabled = false; }
});

async function loadMetrics() {
  try {
    const m = await api("/api/metrics");
    const cols = [["accuracy","Accuracy"],["precision","Precision"],["recall","Recall"],["f1","F1-Score"],["fpr","FPR"]];
    const t = $("perfTable");
    t.innerHTML = "<thead><tr><th>Model</th>" + cols.map((c) => `<th>${c[1]}</th>`).join("") + "</tr></thead>";
    const tb = document.createElement("tbody");
    for (const r of m.results) {
      const tr = document.createElement("tr");
      if (r.model.includes("Proposed")) tr.className = "win";
      tr.innerHTML = `<td></td>` + cols.map((c) => `<td>${r[c[0]].toFixed(2)}%</td>`).join("");
      tr.firstChild.textContent = r.model;
      tb.appendChild(tr);
    }
    t.appendChild(tb);
    $("perfNote").textContent = `Evaluated on ${m.test_size} held-out test patients.`;
    const top = m.importance.slice(0, 8), max = top[0].importance || 1;
    const names = Object.fromEntries(schema.map((f) => [f.name, f.label]));
    $("importance").innerHTML = "";
    for (const i of top) {
      const row = document.createElement("div"); row.className = "bar";
      const l = document.createElement("span"); l.textContent = names[i.feature] || i.feature;
      const b = document.createElement("div"); b.style.width = Math.max(4, (i.importance / max) * 60) + "%";
      row.append(l, b); $("importance").appendChild(row);
    }
  } catch (err) { $("perfNote").textContent = err.message + " Run train_model.py first."; }
}

(async function init() {
  try {
    schema = await api("/api/schema");
    buildForm();
    $("sampleCkd").onclick = () => fill(SAMPLES.ckd);
    $("sampleHealthy").onclick = () => fill(SAMPLES.healthy);
    loadMetrics();
  } catch (err) {
    $("fields").textContent = "Cannot reach the backend. Start it with: python app.py";
  }
})();
