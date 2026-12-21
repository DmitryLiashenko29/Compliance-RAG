const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const {test} = require('node:test');

const html = readFileSync(join(__dirname, '../static/index.html'), 'utf8');
const script = new vm.Script(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
const tick = () => new Promise(resolve => setImmediate(resolve));
const reply = (data, status = 200) => ({ status, ok: status < 400, text: async () => JSON.stringify(data) });
const initialDocs = {documents: [{doc_id: 'old', company: 'Сбер', document: 'Правила', version: 'v1'}], companies: ['Сбер']};
const newDocs = {documents: [{doc_id: 'new', company: 'Додо', document: 'Политика', version: 'v1'}], companies: ['Додо']};

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return {promise, resolve};
}

class Element {
  value = '';
  checked = true;
  disabled = false;
  files = [];
  handlers = {};
  children = [];
  style = {};
  classList = {add() {}, remove() {}};

  set innerHTML(html) {
    this.html = html;
    this.children = [];
    if (html.startsWith('<option')) {
      this.value = '';
      this.children.push({value: ''});
    }
  }

  get options() { return this.children; }
  addEventListener(name, fn) { this.handlers[name] = fn; }
  appendChild(child) { this.children.push(child); }
  setAttribute() {}
  querySelector() { return new Element(); }
  querySelectorAll() { return []; }
  remove() {}
  focus() {}
}

async function setup(responses = {}) {
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const calls = [];
  const context = {
    document: {getElementById: element, createElement: () => new Element()},
    fetch: async (path, options) => {
      calls.push({path, options});
      const scripted = responses[path]?.shift();
      if (scripted) return scripted;
      if (path === '/api/config') return reply({backend: 'openai_compatible', llm_model: 'test'});
      if (path === '/api/documents') return reply(initialDocs);
      if (path === '/api/ask-async') return reply({job_id: 'job'});
      if (path === '/api/ask-status/job') return reply({status: 'done', result: {answer: 'Готово'}});
      throw new Error('Unexpected request: ' + path);
    },
    FormData: class {append() {}},
    AbortSignal,
    setTimeout: fn => setImmediate(fn),
    alert() {},
  };
  script.runInNewContext(context);
  await tick();
  element('questionInput').value = 'Вопрос пользователя';
  element('fileInput').files = [{name: 'new.pdf'}];
  const submit = id => element(id).handlers.submit({preventDefault() {}});
  return {element, submit, calls};
}

test('Вопрос ждёт загрузки и обновления фильтра, текст сохраняется', async () => {
  const upload = deferred();
  const refresh = deferred();
  const ui = await setup({
    '/api/upload': [upload.promise],
    '/api/documents': [reply(initialDocs), refresh.promise],
  });
  const result = ui.submit('uploadForm');
  assert.equal(ui.element('askBtn').disabled, true);
  await ui.submit('askForm');
  assert.equal(ui.element('questionInput').value, 'Вопрос пользователя');
  upload.resolve(reply({company: 'Додо', doc_ids: ['new'], added_chunks: 2}));
  await tick();
  assert.equal(ui.element('askBtn').disabled, true);
  assert.match(ui.element('uploadStatus').textContent, /Обновляем список/);
  refresh.resolve(reply(newDocs));
  await result;
  assert.equal(ui.element('askBtn').disabled, false);
  assert.match(ui.element('uploadStatus').textContent, /Проиндексировано/);
  await ui.submit('askForm');
  const sent = ui.calls.find(x => x.path === '/api/ask-async');
  assert.equal(JSON.parse(sent.options.body).doc_id, 'new');
});

test('Отправка вопроса блокирует загрузку до завершения ответа', async () => {
  const ask = deferred();
  const ui = await setup({'/api/ask-async': [ask.promise]});
  const result = ui.submit('askForm');
  assert.equal(ui.element('uploadBtn').disabled, true);
  await ui.submit('uploadForm');
  assert.equal(ui.calls.some(x => x.path === '/api/upload'), false);
  ask.resolve(reply({job_id: 'job'}));
  await result;
  assert.equal(ui.element('uploadBtn').disabled, false);
});

test('Успех загрузки не превращается в ошибку загрузки при сбое обновления списка', async () => {
  const ui = await setup({
    '/api/upload': [reply({company: 'Додо', doc_ids: ['new'], added_chunks: 2})],
    '/api/documents': [reply(initialDocs), reply({detail: 'Временно недоступно'}, 503)],
  });
  await ui.submit('uploadForm');
  assert.match(ui.element('uploadStatus').textContent, /Документ проиндексирован/);
  assert.match(ui.element('uploadStatus').textContent, /обновите страницу/i);
  assert.equal(ui.element('uploadBtn').disabled, false);
});

test('Ошибка обработчика вопроса завершает опрос сразу', async () => {
  const ui = await setup({'/api/ask-status/job': [reply({status: 'error', detail: 'Сервер модели не ответил'})]});
  await ui.submit('askForm');
  assert.equal(ui.calls.filter(x => x.path === '/api/ask-status/job').length, 1);
  assert.equal(ui.element('askBtn').disabled, false);
});

test('Ошибка файла освобождает кнопки и сохраняет файл для повторной попытки', async () => {
  const ui = await setup({'/api/upload': [reply({detail: 'Не удалось прочитать PDF'}, 400)]});
  await ui.submit('uploadForm');
  assert.match(ui.element('uploadStatus').textContent, /Не удалось прочитать PDF/);
  assert.equal(ui.element('fileInput').files[0].name, 'new.pdf');
  assert.equal(ui.element('askBtn').disabled, false);
  assert.equal(ui.element('uploadBtn').disabled, false);
});

test('Несколько временных ошибок статуса подряд завершают ожидание', async () => {
  const temporary = reply({detail: 'Временно недоступно'}, 503);
  const ui = await setup({'/api/ask-status/job': [temporary, temporary, temporary]});
  await ui.submit('askForm');
  const polls = ui.calls.filter(x => x.path === '/api/ask-status/job');
  assert.equal(polls.length, 3);
  assert.ok(polls.every(call => call.options.signal instanceof AbortSignal));
  assert.equal(ui.element('askBtn').disabled, false);
  assert.equal(ui.element('uploadBtn').disabled, false);
});

test('Смена файла меняет автоматическое название, но сохраняет введённое вручную', async () => {
  const ui = await setup();
  const select = file => ui.element('fileInput').handlers.change({target: {files: [{name: file}]}});
  const name = ui.element('docNameInput');
  select('first.pdf');
  assert.equal(name.value, 'first');
  select('second.md');
  assert.equal(name.value, 'second');
  name.value = 'Политика';
  select('third.txt');
  assert.equal(name.value, 'Политика');
});

test('Пустая база предлагает загрузку и не отправляет вопрос без документов', async () => {
  const ui = await setup({
    '/api/documents': [reply({companies: [], documents: []})],
  });
  assert.equal(ui.element('startActions').hidden, false);
  assert.equal(ui.element('askForm').hidden, true);
  await ui.submit('askForm');
  assert.equal(ui.calls.some(x => x.path === '/api/ask-async'), false);
});

test('Выбор всех документов сбрасывает оба фильтра и сохраняет черновик', async () => {
  const ui = await setup();
  ui.element('companySelect').value = 'Сбер';
  ui.element('docSelect').value = 'old';
  ui.element('allDocs').handlers.click();
  assert.equal(ui.element('questionInput').value, 'Вопрос пользователя');
  await ui.submit('askForm');
  const payload = JSON.parse(ui.calls.find(x => x.path === '/api/ask-async').options.body);
  assert.equal(payload.company, null);
  assert.equal(payload.doc_id, null);
});

test('Метки редакций сохраняют номер версии и названия нестандартных версий', async () => {
  const ui = await setup({
    '/api/documents': [reply({
      companies: ['Reddit'],
      documents: ['2026-11-06_R2_735fc4b', 'v1-alpha'].map((version, i) => ({
        company: 'Reddit', document: 'Правила', doc_id: String(i), version, is_latest: !i,
      })),
    })],
  });
  const list = ui.element('docList').children;
  assert.match(list[1].html, /6 ноя 2026 · R2/);
  assert.match(list[1].html, /2026-11-06_R2_735fc4b/);
  assert.match(list[2].html, /v1-alpha · Архив/);
});
