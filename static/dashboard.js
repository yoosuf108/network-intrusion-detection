const $ = id => document.getElementById(id);
const csrf = document.querySelector('meta[name=csrf]').content;
const groups = {BENIGN: '#839958', DoS: '#d3968c', PortScan: '#105666', DDoS: '#0a3323',
                'Brute Force': '#b08968', 'Web Attack': '#7f4f4a', Other: '#9aa5a0'};
const names = Object.keys(groups);
let adjusting = false;

const chart = new Chart($('chart'), {
  type: 'doughnut',
  data: {labels: names, datasets: [{data: names.map(() => 0), backgroundColor: Object.values(groups), borderColor: '#fff'}]},
  options: {maintainAspectRatio: false, cutout: '52%', plugins: {legend: {position: 'bottom', labels: {boxWidth: 18, font: {size: 11}}}}}
});

async function call(path, body) {
  const options = body === undefined ? {} :
    {method: 'POST', headers: {'Content-Type': 'application/json', 'X-CSRF-Token': csrf}, body: JSON.stringify(body)};
  const response = await fetch('/api/' + path, options);
  if (response.status === 401) { location.href = '/login'; }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Request failed');
  return data;
}

function cell(row, text, className) {
  const td = row.insertCell();
  const span = document.createElement('span');
  span.textContent = text;
  if (className) span.className = className;
  td.append(span);
}

function show(data) {
  $('start').disabled = data.running;
  $('stop').disabled = !data.running;
  $('state').textContent = data.running ? 'System Active' : 'System Idle';
  $('state').classList.toggle('on', data.running);
  $('message').textContent = data.running ? 'Network traffic simulation active. Monitoring for threats...'
    : data.total ? 'Simulation stopped.' : 'Press Start to replay network traffic.';
  $('email').textContent = data.email;
  $('total').textContent = data.total;
  $('threats').textContent = data.threats;
  if (data.seconds !== null) {
    $('time').textContent = [data.seconds / 60, data.seconds % 60].map(n => String(Math.floor(n)).padStart(2, '0')).join(':');
  }
  if (data.threshold !== null && !adjusting) {
    $('threshold').value = data.threshold;
    $('threshold-value').textContent = data.threshold + '%';
  }
  chart.data.datasets[0].data = names.map(name => data.groups[name] || 0);
  chart.update('none');

  const body = document.createElement('tbody');
  for (const d of data.detections) {
    const row = body.insertRow(), kind = d.status.toLowerCase();
    cell(row, d.timestamp);
    cell(row, d.source_ip, 'mono');
    cell(row, d.dest_ip, 'mono');
    cell(row, d.attack_type, 'tag ' + kind);
    cell(row, d.confidence.toFixed(1) + '%', kind);
    cell(row, d.status, 'status ' + kind);
  }
  if (!data.detections.length) cell(body.insertRow(), 'No traffic analysed yet.');
  body.id = 'rows';
  $('rows').replaceWith(body);
}

async function refresh() {
  try { show(await call('status')); }
  catch (error) { $('message').textContent = 'Cannot reach the server. Is app.py still running?'; }
}

async function act(path, body = {}) {
  try { await call(path, body); await refresh(); }
  catch (error) { $('message').textContent = error.message; }
}

$('start').onclick = () => act('start', {threshold: +$('threshold').value});
$('stop').onclick = () => act('stop');
$('clear').onclick = () => act('clear');
$('threshold').oninput = () => { adjusting = true; $('threshold-value').textContent = $('threshold').value + '%'; };
$('threshold').onchange = async () => { await act('threshold', {threshold: +$('threshold').value}); adjusting = false; };

refresh();
setInterval(refresh, 1000);
