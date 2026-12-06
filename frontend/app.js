const $ = id => document.getElementById(id);
const labels = {layers:'Transformer layers',embed_dim:'Embedding dimension',heads:'Attention heads',mlp_ratio:'MLP ratio',bias:'Bias',log10_learning_rate:'Learning rate',batch_size:'Batch size',dropout:'Dropout',epoch:'Epochs'};
const defaults={layers:5,embed_dim:320,heads:8,mlp_ratio:4,bias:1,log10_learning_rate:Math.log10(.0005),batch_size:8,dropout:.2,epoch:20};
const API_BASE = "https://nio-gpt-parameter-optimization-fastapi.onrender.com";

async function api(path, options) {
    const response = await fetch(API_BASE + path, options);
    const data = await response.json();

    if (!response.ok) {
        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : JSON.stringify(data.detail || data)
        );
    }

    return data;
}
function format(v){return typeof v==='number'?Number(v.toPrecision(7)).toString():String(v);}
function card(parent,label,value){const d=document.createElement('div');d.className='result';const s=document.createElement('span');s.textContent=label;const b=document.createElement('strong');b.textContent=format(value);d.append(s,b);parent.append(d);}
async function init(){try{await api('/health');$('status').textContent='● Model online';const meta=await api('/metadata');for(const key of meta.feature_order){const label=document.createElement('label');label.textContent=labels[key]||key;const select=document.createElement('select');select.name=key;for(const value of meta.input_space[key].allowed_values){const opt=document.createElement('option');opt.value=value;opt.textContent=key==='bias'?(value?'Enabled':'Disabled'):key==='log10_learning_rate'?format(10**value):format(value);if(Math.abs(value-defaults[key])<1e-6)opt.selected=true;select.append(opt);}label.append(select);$('fields').append(label);}const dims=document.querySelector('[name=embed_dim]'),heads=document.querySelector('[name=heads]');function compatible(){for(const o of heads.options)o.disabled=Number(dims.value)%Number(o.value)!==0;if(heads.selectedOptions[0]?.disabled)heads.value=[...heads.options].find(o=>!o.disabled)?.value||'';}dims.addEventListener('change',compatible);compatible();$('predict-button').disabled=false;}catch(e){$('status').textContent='Connection error';$('predict-error').textContent=e.message;}}
$('predict-form').addEventListener('submit',async e=>{e.preventDefault();const button=$('predict-button');button.disabled=true;$('predict-error').textContent='';$('prediction').hidden=true;try{const data=Object.fromEntries([...new FormData(e.target)].map(([k,v])=>[k,Number(v)]));data.learning_rate=10**data.log10_learning_rate;delete data.log10_learning_rate;data.bias=Boolean(data.bias);const r=await api('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});const out=$('prediction');out.replaceChildren();card(out,'Predicted validation loss',r.predicted_val_loss);card(out,'Predicted perplexity',r.predicted_perplexity);card(out,'Ensemble standard deviation',r.ensemble_std);out.hidden=false;}catch(e){$('predict-error').textContent=e.message;}finally{button.disabled=false;}});
$('recommend').addEventListener('click',async()=>{const button=$('recommend');button.disabled=true;$('nio-error').textContent='';$('recommendation').hidden=true;try{const r=await api('/recommendation');const out=$('recommendation');out.replaceChildren();for(const [name,values] of [['Saved NIO recommendation',r.nio],['Saved random-search baseline',r.random_baseline]]){if(!values)continue;const h=document.createElement('h3');h.textContent=name;const grid=document.createElement('div');grid.className='results';for(const [k,v] of Object.entries(values))card(grid,labels[k]||k.replaceAll('_',' '),v);out.append(h,grid);}out.hidden=false;}catch(e){$('nio-error').textContent=e.message;}finally{button.disabled=false;}});
async function metrics(){try{const r=await api('/metrics');$('raw-metrics').textContent=JSON.stringify(r,null,2);const test=r.test||r.test_metrics||r.metrics?.test||r.ensemble?.test||r.ensemble_test||r;for(const k of ['r2','rmse','mae'])if(typeof test[k]==='number')card($('metrics'),'Test '+k.toUpperCase(),test[k]);}catch(e){$('metrics-error').textContent=e.message;}}
for(const img of document.querySelectorAll('figure img'))img.addEventListener('error',()=>{img.hidden=true;img.parentElement.querySelector('figcaption').textContent+=' — image not copied yet';});init();metrics();

const livePanel = document.createElement("div");

livePanel.innerHTML = `
    <hr>
    <p class="eyebrow">LIVE NEURAL INPUT OPTIMIZATION</p>
    <h2>Find your architecture.</h2>

    <div class="fields">
        <label>Parameter budget
            <select id="budget">
                <option value="3000000">3 Million</option>
                <option value="6000000">6 Million</option>
                <option value="9000000">9 Million</option>
                <option value="12000000" selected>12 Million</option>
            </select>
        </label>

        <label>Starting configurations
            <select id="starts">
                <option value="1">1</option>
                <option value="3">3</option>
                <option value="6">6</option>
                <option value="12" selected>12</option>
            </select>
        </label>

        <label>Optimization steps
            <select id="steps">
                <option value="50">50</option>
                <option value="100">100</option>
                <option value="250" selected>250</option>
            </select>
        </label>
    </div>

    <button class="button" id="run-nio">
        Run live optimization ↗
    </button>

    <p id="live-status" role="status"></p>
    <div id="live-results" class="results"></div>
`;

document.getElementById("optimize").appendChild(livePanel);

$("run-nio").addEventListener("click", async () => {

    $("run-nio").disabled = true;
    $("live-status").textContent = "Optimizing GPT parameters...";
    $("live-results").replaceChildren();

    try {

        const response = await api("/optimize", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                max_parameters: Number($("budget").value),
                n_starts: Number($("starts").value),
                steps: Number($("steps").value)
            })
        });

        for (const [key, value] of Object.entries(
            response.best_configuration
        )) {
            card(
                $("live-results"),
                labels[key] || key.replaceAll("_", " "),
                value
            );
        }

        $("live-status").textContent =
            "Optimization complete. " +
            response.total_steps + " steps performed.";

    } catch (error) {

        $("live-status").textContent = error.message;

    } finally {

        $("run-nio").disabled = false;
    }
});
