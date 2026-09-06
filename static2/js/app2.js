/**
 * SDG 보고서 작성 워크플로 (main2) 프런트엔드
 */
(function () {
  'use strict';

  var state = {
    role: 'org_admin',
    deptId: null,
    selectedDeptSetId: null,
    departments: [],
    sets: [],
  };

  function escapeHtml(str) {
    var div = document.createElement('div');
    div.textContent = str == null ? '' : String(str);
    return div.innerHTML;
  }

  function fmtDate(s) {
    return s ? String(s).replace('T', ' ') : '—';
  }

  // ── 탭/역할 전환 ────────────────────────────────────────────────────
  function activateTab(tabId) {
    document.querySelectorAll('.wf-tab-btn').forEach(function (btn) {
      btn.classList.toggle('active', btn.dataset.tab === tabId);
    });
    document.querySelectorAll('.wf-pane').forEach(function (pane) {
      pane.classList.toggle('active', pane.id === tabId);
    });
  }

  function applyRoleVisibility() {
    var firstVisible = null;
    document.querySelectorAll('.wf-tab-btn').forEach(function (btn) {
      var roles = (btn.dataset.roles || '').split(',');
      var visible = roles.indexOf(state.role) !== -1;
      btn.classList.toggle('role-hidden', !visible);
      if (visible && !firstVisible) firstVisible = btn.dataset.tab;
    });
    var activeBtn = document.querySelector('.wf-tab-btn.active');
    var activeVisible = activeBtn && !activeBtn.classList.contains('role-hidden');
    if (!activeVisible && firstVisible) activateTab(firstVisible);

    var deptSelect = document.getElementById('dept-select');
    var needsDept = state.role === 'dept_staff' || state.role === 'dept_manager';
    deptSelect.classList.toggle('d-none', !needsDept);
  }

  function populateDeptSelect() {
    var sel = document.getElementById('dept-select');
    sel.innerHTML = '<option value="">부서 선택…</option>';
    state.departments.slice().sort(function (a, b) {
      return a.name.localeCompare(b.name, 'ko');
    }).forEach(function (d) {
      var opt = document.createElement('option');
      opt.value = d.id;
      opt.textContent = d.name;
      sel.appendChild(opt);
    });
  }

  // ── API 헬퍼 ────────────────────────────────────────────────────────
  function apiGet(url) {
    return fetch(url).then(function (r) { return r.json(); });
  }
  function apiForm(url, formData, method) {
    return fetch(url, { method: method || 'POST', body: formData }).then(function (r) {
      if (!r.ok) {
        return r.json().then(function (e) { throw new Error(e.detail || r.statusText); });
      }
      return r.json();
    });
  }
  function apiDelete(url) {
    return fetch(url, { method: 'DELETE' }).then(function (r) {
      if (!r.ok) {
        return r.json().then(function (e) { throw new Error(e.detail || r.statusText); });
      }
      return r.json();
    });
  }

  // ═══ ① 지표셋 업로드 ═══════════════════════════════════════════════
  function loadDepartments() {
    return apiGet('/api/w/departments').then(function (data) {
      state.departments = data.departments || [];
      populateDeptSelect();
    });
  }

  function loadIndicatorSets() {
    return apiGet('/api/w/indicator-sets').then(function (data) {
      state.sets = data.sets || [];
      renderSetsList();
      renderAssignSetSelect();
    });
  }

  function avgSimBadgeClass(avg) {
    if (avg >= 0.8) return 'avg-sim-blue';
    if (avg >= 0.6) return 'avg-sim-green';
    if (avg >= 0.4) return 'avg-sim-orange';
    return 'avg-sim-red';
  }

  function renderSetsList() {
    var wrap = document.getElementById('sets-list');
    if (!state.sets.length) {
      wrap.innerHTML = '<p class="text-muted small mb-0">업로드된 지표셋이 없습니다.</p>';
      return;
    }
    wrap.innerHTML = '';
    state.sets.forEach(function (s) {
      var item = document.createElement('div');
      item.className = 'wf-item';
      var avgSimHtml = s.avg_similarity != null
        ? '<span class="avg-sim-badge ' + avgSimBadgeClass(s.avg_similarity) + '">평균 유사도 ' + s.avg_similarity.toFixed(3) + '</span>'
        : '';
      item.innerHTML =
        '<div class="wf-item-main">' +
          '<div class="wf-item-title">' + escapeHtml(s.org_name) + ' <span class="text-muted small">(' + escapeHtml(s.reference_set) + ' 기준)</span></div>' +
          '<div class="wf-item-meta">지표 ' + s.indicator_count + '건 · 부서배정 ' + s.matched_count + '건 · ' + fmtDate(s.created_at) + '</div>' +
        '</div>' +
        avgSimHtml +
        '<button type="button" class="btn btn-outline-secondary btn-sm view-set-btn" data-id="' + s.id + '">상세 보기</button>' +
        '<button type="button" class="btn btn-outline-danger btn-sm delete-set-btn" data-id="' + s.id + '">삭제</button>';
      item.querySelector('.view-set-btn').addEventListener('click', function () {
        viewSetDetail(s.id);
      });
      item.querySelector('.delete-set-btn').addEventListener('click', function () {
        deleteIndicatorSet(s.id, s.org_name);
      });
      wrap.appendChild(item);
    });
  }

  function deleteIndicatorSet(setId, orgName) {
    if (!window.confirm('"' + orgName + '" 지표셋을 삭제하시겠습니까?\n관련된 부서 배정과 제출 내역도 함께 삭제됩니다.')) {
      return;
    }
    apiDelete('/api/w/indicator-sets/' + setId)
      .then(function () {
        loadIndicatorSets();
      })
      .catch(function (err) {
        window.alert('삭제 실패: ' + err.message);
      });
  }

  function similarityClass(sim) {
    if (sim == null) return '';
    if (sim >= 0.8) return 'sim-high';
    if (sim >= 0.6) return 'sim-mid';
    if (sim <= 0.4) return 'sim-low';
    return '';
  }

  // ── 정합성 검사 결과: 목표 → 세부목표 → 지표번호 단계적 드릴다운 ──────
  var detailState = { setId: null, indicators: [], orgLabel: '', refLabel: '', goalNo: null, targetNo: null };

  function avgSimilarity(rows) {
    var withSim = rows.filter(function (r) { return r.similarity != null; });
    if (!withSim.length) return null;
    var sum = withSim.reduce(function (acc, r) { return acc + r.similarity; }, 0);
    return sum / withSim.length;
  }

  function simBarColor(avg) {
    if (avg == null) return '#ced4da';
    if (avg >= 0.8) return '#3fae56';
    if (avg >= 0.6) return '#adb5bd';
    if (avg <= 0.4) return '#e6798a';
    return '#8aa7c7';
  }

  function renderSimBarChart(containerId, groups, onBarClick) {
    // groups: [{key, label, count, avg}], avg 0~1 -> 막대 높이(%)로 환산
    var container = document.getElementById(containerId);
    var html = '<div class="sim-bar-chart">';
    groups.forEach(function (g) {
      var pct = g.avg != null ? Math.round(g.avg * 100) : 0;
      var heightPct = Math.max(pct, 3); // 0이어도 살짝 보이게
      html += '<div class="sim-bar-col" data-key="' + escapeHtml(String(g.key)) + '" title="' + escapeHtml(g.label) + ' · 평균 유사도 ' + (g.avg != null ? g.avg.toFixed(3) : '—') + ' · ' + g.count + '건">' +
        '<div class="sim-bar-value">' + (g.avg != null ? g.avg.toFixed(2) : '—') + '</div>' +
        '<div class="sim-bar-track"><div class="sim-bar-fill" style="height:' + heightPct + '%;background:' + simBarColor(g.avg) + ';"></div></div>' +
        '<div class="sim-bar-label">' + escapeHtml(g.label) + '</div>' +
        '<div class="sim-bar-count">' + g.count + '건</div>' +
        '</div>';
    });
    html += '</div>';
    container.innerHTML = html;
    container.querySelectorAll('.sim-bar-col').forEach(function (col) {
      col.addEventListener('click', function () { onBarClick(col.dataset.key); });
    });
  }

  function renderGoalLevel() {
    var groups = {};
    detailState.indicators.forEach(function (ind) {
      var key = ind.goal_no != null ? ind.goal_no : '미지정';
      if (!groups[key]) groups[key] = [];
      groups[key].push(ind);
    });
    var goalList = Object.keys(groups)
      .sort(function (a, b) { return (a === '미지정' ? 999 : Number(a)) - (b === '미지정' ? 999 : Number(b)); })
      .map(function (key) {
        return { key: key, label: '목표 ' + key, count: groups[key].length, avg: avgSimilarity(groups[key]) };
      });

    document.getElementById('set-detail-breadcrumb').innerHTML =
      '<span class="breadcrumb-current">전체 목표 (' + goalList.length + '개)</span>';
    document.getElementById('set-detail-subtitle').textContent = '목표별 평균 유사도 - 막대를 클릭하면 세부목표로 이동합니다.';
    document.getElementById('set-detail-indicator-table').innerHTML = '';
    renderSimBarChart('set-detail-table', goalList, function (goalKey) {
      detailState.goalNo = goalKey === '미지정' ? null : Number(goalKey);
      renderTargetLevel();
    });
  }

  function renderTargetLevel() {
    var goalIndicators = detailState.indicators.filter(function (ind) {
      return (detailState.goalNo == null && ind.goal_no == null) || ind.goal_no === detailState.goalNo;
    });
    var groups = {};
    goalIndicators.forEach(function (ind) {
      var key = ind.target_no || '미지정';
      if (!groups[key]) groups[key] = [];
      groups[key].push(ind);
    });
    var targetList = Object.keys(groups).sort().map(function (key) {
      return { key: key, label: key === '미지정' ? '미지정' : key, count: groups[key].length, avg: avgSimilarity(groups[key]) };
    });

    document.getElementById('set-detail-breadcrumb').innerHTML =
      '<button type="button" class="btn btn-link btn-sm p-0 breadcrumb-link" id="bc-goal">전체 목표</button>' +
      ' <span class="text-muted">›</span> ' +
      '<span class="breadcrumb-current">목표 ' + (detailState.goalNo != null ? detailState.goalNo : '미지정') + ' · 세부목표 (' + targetList.length + '개)</span>';
    document.getElementById('bc-goal').addEventListener('click', renderGoalLevel);
    document.getElementById('set-detail-subtitle').textContent = '세부목표별 평균 유사도 및 지표번호별 상세 매칭 결과.';
    renderSimBarChart('set-detail-table', targetList, function (targetKey) {
      // 막대 클릭 시 해당 세부목표만 강조 필터링 (재클릭하면 전체로 복귀)
      var newTarget = targetKey === '미지정' ? null : targetKey;
      detailState.targetNo = detailState.targetNo === newTarget ? undefined : newTarget;
      renderTargetIndicatorTable(goalIndicators);
    });
    detailState.targetNo = undefined;
    renderTargetIndicatorTable(goalIndicators);
  }

  function renderIndicatorTable(rows) {
    var html = '<table class="wf-table"><thead><tr>' +
      '<th>지자체 지표번호</th><th>지자체 지표 (' + detailState.orgLabel + ')</th>' +
      '<th>기준 지표번호</th><th>기준 지표 (' + detailState.refLabel + ')</th>' +
      '<th>유사도</th><th>매칭여부</th><th>담당부서</th>' +
      '</tr></thead><tbody>';
    rows.forEach(function (ind) {
      var matchClass = ind.match_status === '매칭' ? 'match-ok' : 'match-bad';
      var simClass = similarityClass(ind.similarity);
      html += '<tr>' +
        '<td>' + escapeHtml(ind.indicator_no) + '</td>' +
        '<td>' + escapeHtml(ind.indicator) + '</td>' +
        '<td>' + escapeHtml(ind.ref_indicator_no || '—') + '</td>' +
        '<td>' + escapeHtml(ind.ref_indicator) + '</td>' +
        '<td class="' + simClass + '">' + (ind.similarity != null ? ind.similarity : '—') + '</td>' +
        '<td class="' + matchClass + '">' + escapeHtml(ind.match_status) + '</td>' +
        '<td>' + (ind.dept_names && ind.dept_names.length
          ? ind.dept_names.map(escapeHtml).join(', ')
          : '<span class="text-muted">미배정</span>') + '</td>' +
        '</tr>';
    });
    html += '</tbody></table>';
    return html;
  }

  // 세부목표 화면 하단: 특정 세부목표를 클릭하지 않은 상태면 목표 전체 지표를,
  // 클릭한 상태면 해당 세부목표 지표만 걸러서 같은 화면에 테이블로 표시한다.
  function renderTargetIndicatorTable(goalIndicators) {
    var filtered = detailState.targetNo === undefined
      ? goalIndicators
      : goalIndicators.filter(function (ind) {
          return (detailState.targetNo == null && !ind.target_no) || ind.target_no === detailState.targetNo;
        });
    var titleText = detailState.targetNo === undefined
      ? '지표번호별 상세 매칭 결과 (전체 세부목표, ' + filtered.length + '건)'
      : '지표번호별 상세 매칭 결과 (세부목표 ' + (detailState.targetNo != null ? escapeHtml(detailState.targetNo) : '미지정') + ', ' + filtered.length + '건)';

    var wrap = document.getElementById('set-detail-indicator-table');
    wrap.innerHTML = '<div class="wf-subtitle" style="font-size:0.95rem;margin-top:0.8rem;">' + titleText + '</div>' +
      renderIndicatorTable(filtered);
  }

  function viewSetDetail(setId) {
    apiGet('/api/w/indicator-sets/' + setId).then(function (data) {
      var card = document.getElementById('set-detail-card');
      card.classList.remove('d-none');
      document.getElementById('set-detail-title').textContent =
        data.set.org_name + ' - 정합성 검사 결과 (' + data.indicators.length + '건)';

      detailState = {
        setId: setId,
        indicators: data.indicators,
        orgLabel: escapeHtml(data.set.org_name || '지자체'),
        refLabel: escapeHtml(data.set.reference_set || '기준 데이터'),
        goalNo: null,
        targetNo: null,
      };
      renderGoalLevel();
      card.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }

  function deptNameById(id) {
    var d = state.departments.find(function (x) { return x.id === id; });
    return d ? d.name : ('부서#' + id);
  }

  var _REFERENCE_SHEET_HINTS = ['UN_SDG', 'UN_통계청', 'K_SDGs', 'UN_SDGs', '통계청(UN)'];

  function _guessDefaultOption(sheetNames, preferReference) {
    // 기관명 칸: 기준 데이터로 보이지 않는 첫 시트를 기본 추정. 기준 데이터 칸: 기준 데이터로 보이는 첫 시트를 기본 추정.
    for (var i = 0; i < sheetNames.length; i++) {
      var isRef = _REFERENCE_SHEET_HINTS.indexOf(sheetNames[i]) !== -1;
      if (preferReference === isRef) return sheetNames[i];
    }
    return sheetNames[0] || '';
  }

  function populateSheetSelects(sheetNames) {
    var orgSel = document.getElementById('up-org-select');
    var refSel = document.getElementById('up-reference');
    [orgSel, refSel].forEach(function (sel) { sel.innerHTML = ''; sel.disabled = false; });

    sheetNames.forEach(function (name) {
      var o1 = document.createElement('option');
      o1.value = name; o1.textContent = name;
      orgSel.appendChild(o1);
      var o2 = document.createElement('option');
      o2.value = name; o2.textContent = name;
      refSel.appendChild(o2);
    });

    orgSel.value = _guessDefaultOption(sheetNames, false);
    refSel.value = _guessDefaultOption(sheetNames, true);
    document.getElementById('up-submit-btn').disabled = false;
  }

  function loadSheetNamesFromFile(file) {
    var orgSel = document.getElementById('up-org-select');
    var refSel = document.getElementById('up-reference');
    orgSel.innerHTML = '<option value="">시트 목록 불러오는 중…</option>';
    refSel.innerHTML = '<option value="">시트 목록 불러오는 중…</option>';
    document.getElementById('up-submit-btn').disabled = true;

    var fd = new FormData();
    fd.append('file', file);
    return apiForm('/api/w/sheet-names', fd)
      .then(function (data) {
        if (!data.sheets || !data.sheets.length) {
          throw new Error('파일에서 시트를 찾지 못했습니다.');
        }
        populateSheetSelects(data.sheets);
      })
      .catch(function (err) {
        orgSel.innerHTML = '<option value="">불러오기 실패</option>';
        refSel.innerHTML = '<option value="">불러오기 실패</option>';
        alert('시트 목록을 불러오지 못했습니다: ' + err.message);
      });
  }

  function loadDefaultFileIntoInput(fileInput, hintEl) {
    if (hintEl) hintEl.textContent = '⏳ 기본 제공 파일을 불러오는 중…';
    return apiGet('/api/w/default-excel-orgs').then(function (meta) {
      if (!meta.exists) {
        if (hintEl) hintEl.textContent = '기본 제공 파일(' + meta.filename + ')이 없습니다. 파일을 직접 선택하세요.';
        return;
      }
      return fetch('/api/w/default-excel-file')
        .then(function (res) {
          if (!res.ok) throw new Error('기본 파일을 내려받지 못했습니다.');
          return res.blob();
        })
        .then(function (blob) {
          var file = new File([blob], meta.filename, { type: blob.type });
          var dt = new DataTransfer();
          dt.items.add(file);
          fileInput.files = dt.files;
          if (hintEl) hintEl.textContent = '';
          return loadSheetNamesFromFile(file);
        });
    }).catch(function (err) {
      if (hintEl) hintEl.textContent = '⚠️ ' + err.message;
    });
  }

  function initUploadForm() {
    var form = document.getElementById('upload-form');
    var fileInput = document.getElementById('up-file');
    var fileHint = document.getElementById('up-file-hint');

    fileInput.addEventListener('change', function () {
      if (fileInput.files.length) loadSheetNamesFromFile(fileInput.files[0]);
    });

    // 페이지 진입 시 기본 제공 SDGs지표통합.xlsx를 파일 입력에 자동으로 채워, '파일 선택'으로
    // 직접 다른 파일을 고르지 않는 한 바로 사용할 수 있게 한다.
    loadDefaultFileIntoInput(fileInput, fileHint);

    form.addEventListener('submit', function (e) {
      e.preventDefault();
      if (!fileInput.files.length) { alert('Excel 파일을 업로드하세요.'); return; }
      var orgName = document.getElementById('up-org-select').value;
      var referenceSet = document.getElementById('up-reference').value;
      if (!orgName) { alert('기관명(시트)을 선택하세요.'); return; }
      if (!referenceSet) { alert('기준 데이터(시트)를 선택하세요.'); return; }
      if (orgName === referenceSet) { alert('기관명과 기준 데이터는 서로 다른 시트를 선택해야 합니다.'); return; }

      var fd = new FormData();
      fd.append('file', fileInput.files[0]);
      fd.append('org_name', orgName);
      fd.append('reference_set', referenceSet);
      fd.append('embedding_model', document.getElementById('up-embedding').value);
      fd.append('uploaded_by', '조직관리자');

      var statusEl = document.getElementById('up-status');
      var btn = document.getElementById('up-submit-btn');
      btn.disabled = true;
      statusEl.textContent = '⏳ 정합성 검사 중… (임베딩 모델에 따라 시간이 걸릴 수 있습니다)';

      apiForm('/api/w/indicator-sets', fd)
        .then(function (data) {
          statusEl.textContent = '✅ 완료: 지표 ' + data.indicator_count + '건 평가됨';
          return loadIndicatorSets();
        })
        .catch(function (err) {
          statusEl.textContent = '⚠️ 오류: ' + err.message;
        })
        .finally(function () { btn.disabled = false; });
    });
  }

  // ═══ ② 지표-부서 매칭 ═════════════════════════════════════════════
  function renderAssignSetSelect() {
    var sel = document.getElementById('assign-set-select');
    var current = sel.value;
    sel.innerHTML = '';
    state.sets.forEach(function (s) {
      var opt = document.createElement('option');
      opt.value = s.id;
      opt.textContent = s.org_name + ' (' + s.indicator_count + '건)';
      sel.appendChild(opt);
    });
    if (current) sel.value = current;
    if (sel.value) renderAssignTable(sel.value);

    var viewSel = document.getElementById('assign-view-set-select');
    if (viewSel) {
      var viewCurrent = viewSel.value;
      viewSel.innerHTML = '';
      state.sets.forEach(function (s) {
        var opt = document.createElement('option');
        opt.value = s.id;
        opt.textContent = s.org_name + ' (' + s.indicator_count + '건)';
        viewSel.appendChild(opt);
      });
      if (viewCurrent) viewSel.value = viewCurrent;
      if (viewSel.value) renderAssignView(viewSel.value);
    }
  }

  // ═══ 매칭현황 조회 (읽기 전용) ══════════════════════════════════════
  function populateAssignViewDeptFilter() {
    var filterSel = document.getElementById('assign-view-dept-filter');
    var current = filterSel.value;
    filterSel.innerHTML = '<option value="">전체 부서</option>';
    state.departments.slice().sort(function (a, b) {
      return a.name.localeCompare(b.name, 'ko');
    }).forEach(function (d) {
      var opt = document.createElement('option');
      opt.value = d.id;
      opt.textContent = d.name;
      filterSel.appendChild(opt);
    });
    if (current) filterSel.value = current;
  }

  function renderAssignView(setId) {
    var statusEl = document.getElementById('assign-view-status');
    statusEl.textContent = '⏳ 불러오는 중…';
    apiGet('/api/w/indicator-sets/' + setId).then(function (data) {
      var indicators = data.indicators || [];
      var deptFilter = document.getElementById('assign-view-dept-filter').value;
      var rows = deptFilter
        ? indicators.filter(function (ind) {
            var deptIds = (ind.dept_ids || (ind.dept_id != null ? [ind.dept_id] : [])).map(String);
            return deptIds.indexOf(String(deptFilter)) !== -1;
          })
        : indicators;

      var matchedCount = indicators.filter(function (ind) {
        return (ind.dept_ids && ind.dept_ids.length) || ind.dept_id != null;
      }).length;
      statusEl.textContent = '전체 ' + indicators.length + '건 중 담당부서 배정 ' + matchedCount + '건' +
        (deptFilter ? ' · 필터 결과 ' + rows.length + '건' : '');

      var html = '<table class="wf-table"><thead><tr>' +
        '<th>목표</th><th>세부목표</th><th>지표번호</th><th>지표</th><th>담당부서</th>' +
        '</tr></thead><tbody>';
      rows.forEach(function (ind) {
        var deptNames = ind.dept_names && ind.dept_names.length
          ? ind.dept_names.map(escapeHtml).join(', ')
          : '<span class="text-muted">미배정</span>';
        html += '<tr>' +
          '<td>' + (ind.goal_no != null ? ind.goal_no : '—') + '</td>' +
          '<td>' + escapeHtml(ind.target_no || '—') + '</td>' +
          '<td>' + escapeHtml(ind.indicator_no) + '</td>' +
          '<td>' + escapeHtml(ind.indicator) + '</td>' +
          '<td>' + deptNames + '</td>' +
          '</tr>';
      });
      html += '</tbody></table>';
      document.getElementById('assign-view-table').innerHTML = html;
    });
  }

  function initAssignViewTab() {
    document.getElementById('assign-view-set-select').addEventListener('change', function (e) {
      if (e.target.value) renderAssignView(e.target.value);
    });
    document.getElementById('assign-view-dept-filter').addEventListener('change', function () {
      var setId = document.getElementById('assign-view-set-select').value;
      if (setId) renderAssignView(setId);
    });
  }

  var MAX_DEPTS_PER_INDICATOR = 10;
  var assignState = { indicators: [], selectedIndicatorId: null };

  function renderAssignTable(setId) {
    apiGet('/api/w/indicator-sets/' + setId).then(function (data) {
      assignState.indicators = data.indicators || [];
      assignState.selectedIndicatorId = null;
      renderAssignIndicatorList();
      renderAssignDeptPanel();
    });
  }

  function renderAssignIndicatorList() {
    var wrap = document.getElementById('assign-indicator-list');
    if (!assignState.indicators.length) {
      wrap.innerHTML = '<p class="text-muted small m-2">지표가 없습니다.</p>';
      return;
    }
    var html = '';
    assignState.indicators.forEach(function (ind) {
      var deptIds = ind.dept_ids || (ind.dept_id != null ? [ind.dept_id] : []);
      var active = String(ind.id) === String(assignState.selectedIndicatorId) ? ' active' : '';
      html += '<div class="assign-indicator-row' + active + '" data-indicator-id="' + ind.id + '">' +
        '<span class="assign-indicator-goal">목표 ' + (ind.goal_no != null ? ind.goal_no : '—') + '</span>' +
        '<span class="assign-indicator-no">' + escapeHtml(ind.indicator_no) + '</span>' +
        '<span class="assign-indicator-name">' + escapeHtml(ind.indicator) + '</span>' +
        '<span class="assign-indicator-dept-count">' + deptIds.length + '개 부서</span>' +
        '</div>';
    });
    wrap.innerHTML = html;
    wrap.querySelectorAll('.assign-indicator-row').forEach(function (row) {
      row.addEventListener('click', function () {
        assignState.selectedIndicatorId = row.dataset.indicatorId;
        renderAssignIndicatorList();
        renderAssignDeptPanel();
      });
    });
  }

  function renderAssignDeptPanel() {
    var panel = document.getElementById('assign-dept-panel');
    if (!assignState.selectedIndicatorId) {
      panel.innerHTML = '<p class="text-muted small mb-0">왼쪽에서 지표를 선택하세요.</p>';
      return;
    }
    var ind = assignState.indicators.find(function (i) { return String(i.id) === String(assignState.selectedIndicatorId); });
    if (!ind) return;
    var deptIds = (ind.dept_ids || (ind.dept_id != null ? [ind.dept_id] : [])).map(String);

    var sortedDepts = state.departments.slice().sort(function (a, b) {
      return a.name.localeCompare(b.name, 'ko');
    });
    var assignedDepts = sortedDepts.filter(function (d) { return deptIds.indexOf(String(d.id)) !== -1; });
    var availableDepts = sortedDepts.filter(function (d) { return deptIds.indexOf(String(d.id)) === -1; });

    var assignedHtml = assignedDepts.length
      ? '<div class="assign-dept-btn-grid">' + assignedDepts.map(function (d) {
          return '<button type="button" class="assign-dept-btn selected" data-dept-id="' + d.id + '" data-action="remove">' +
            escapeHtml(d.name) + ' ✕</button>';
        }).join('') + '</div>'
      : '<p class="text-muted small mb-0">배정된 부서가 없습니다.</p>';

    var availableHtml = deptIds.length >= MAX_DEPTS_PER_INDICATOR
      ? '<p class="text-muted small mb-0">최대 ' + MAX_DEPTS_PER_INDICATOR + '개 부서까지 배정되어 더 추가할 수 없습니다.</p>'
      : (availableDepts.length
          ? '<div class="assign-dept-btn-grid">' + availableDepts.map(function (d) {
              return '<button type="button" class="assign-dept-btn" data-dept-id="' + d.id + '" data-action="add">' +
                escapeHtml(d.name) + '</button>';
            }).join('') + '</div>'
          : '<p class="text-muted small mb-0">추가할 수 있는 부서가 없습니다.</p>');

    var html = '<div class="assign-dept-panel-title">' + escapeHtml(ind.indicator_no) + ' ' + escapeHtml(ind.indicator) + '</div>' +
      '<div class="assign-dept-section-label">배정된 담당부서</div>' +
      assignedHtml +
      '<div class="assign-dept-section-label assign-dept-section-label-add">추가 가능한 부서 (클릭해서 담당부서로 지정, 최대 ' + MAX_DEPTS_PER_INDICATOR + '개)</div>' +
      availableHtml +
      '<div class="assign-dept-hint" id="assign-dept-hint"></div>';
    panel.innerHTML = html;

    function saveDeptIds(hint) {
      hint.textContent = '⏳ 저장 중…';
      var fd = new FormData();
      deptIds.forEach(function (id) { fd.append('dept_ids', id); });
      apiForm('/api/w/indicators/' + ind.id + '/assign', fd)
        .then(function () {
          ind.dept_ids = deptIds.slice();
          renderAssignIndicatorList();
          renderAssignDeptPanel();
          // renderAssignDeptPanel()이 패널을 통째로 재렌더링해 hint 엘리먼트가 새로 생성되므로,
          // 재렌더링 이후의 새 엘리먼트를 다시 찾아 메시지를 표시해야 한다.
          var newHint = document.getElementById('assign-dept-hint');
          if (newHint) newHint.textContent = '✅ 저장됨 (' + deptIds.length + '개 부서)';
        })
        .catch(function (err) {
          hint.textContent = '⚠️ 저장 실패: ' + err.message;
        });
    }

    panel.querySelectorAll('.assign-dept-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var deptId = btn.dataset.deptId;
        var hint = document.getElementById('assign-dept-hint');
        if (btn.dataset.action === 'remove') {
          if (!window.confirm('"' + btn.textContent.replace(/\s*✕\s*$/, '') + '" 담당부서 배정을 삭제하시겠습니까?')) {
            return;
          }
          var idx = deptIds.indexOf(deptId);
          if (idx !== -1) deptIds.splice(idx, 1);
        } else {
          if (deptIds.length >= MAX_DEPTS_PER_INDICATOR) {
            hint.textContent = '⚠️ 최대 ' + MAX_DEPTS_PER_INDICATOR + '개 부서까지만 지정할 수 있습니다.';
            return;
          }
          deptIds.push(deptId);
        }
        saveDeptIds(hint);
      });
    });
  }

  function initAssignTab() {
    document.getElementById('assign-set-select').addEventListener('change', function (e) {
      renderAssignTable(e.target.value);
    });
    document.getElementById('assign-auto-btn').addEventListener('click', function () {
      var setId = document.getElementById('assign-set-select').value;
      if (!setId) return;
      var overwrite = document.getElementById('assign-overwrite-check').checked;
      var statusEl = document.getElementById('assign-status');
      statusEl.textContent = '⏳ 배정 중…';
      var url = '/api/w/indicator-sets/' + setId + '/auto-assign?overwrite=' + (overwrite ? 'true' : 'false');
      apiForm(url, new FormData())
        .then(function (data) {
          statusEl.textContent = overwrite
            ? '✅ ' + data.assigned + '건 전체 재배정 완료 (기존 담당부서1 덮어씀)'
            : '✅ 미배정 지표 ' + data.assigned + '건에 담당부서1 배정 완료 (기존 배정은 유지됨)';
          renderAssignTable(setId);
          loadIndicatorSets();
        });
    });
  }

  // ═══ ③ 부서 제출 · AI 분류 (부서 담당자 전용 독립 엑셀 업로드) ═══════
  // 다른 역할(조직관리자의 ③업로드·④매칭 등)과 완전히 무관하게 동작 - DB에 저장하지 않는다.
  var deptUploadToken = null;
  var deptClassifyState = null; // { matchLevel, goalNo, targetNo } - 세분류에 사용
  var deptDocToken = null; // 원본 문서 파일(제출용) 서버 임시 캐시 토큰 - '저장' 버튼에 사용

  function initDeptUploadWidget() {
    var statusEl = document.getElementById('dept-up-status');
    if (!statusEl) return;
    statusEl.textContent = '상단에서 부서와 지표셋을 선택하세요.';
  }

  function initSubmitTab() {
    initDeptUploadWidget();
    initSyntheticTestWidget();

    // '종류'와 'AI 분류 방식'은 <select>이므로 브라우저가 선택 상태를 자연히 유지한다.
    // 폼 전체를 reset()하지 않으므로, 문서 파일만 새로 선택해도 사용자가 바꾸지 않는 한
    // 직전에 고른 값이 다음 제출에도 그대로 적용된다.
    var kindSelect = document.getElementById('sub-kind');
    kindSelect.addEventListener('change', function () {
      var isQuant = kindSelect.value === 'quant';
      document.querySelectorAll('.quant-only').forEach(function (el) { el.classList.toggle('d-none', !isQuant); });
      document.querySelectorAll('.doc-only').forEach(function (el) { el.classList.toggle('d-none', isQuant); });
    });

    // 문서 파일 또는 붙여넣은 이미지를 서버에서 읽어 '내용' 칸에 채운다.
    var docFileInput = document.getElementById('sub-doc-file');
    var docFileStatus = document.getElementById('sub-doc-file-status');
    function extractDocument(file) {
      deptDocToken = null;
      docFileStatus.textContent = '⏳ 문서에서 텍스트 추출 중…';
      var fd = new FormData();
      fd.append('file', file);
      apiForm('/api/w/dept-upload/extract-text', fd)
        .then(function (data) {
          document.getElementById('sub-text').value = data.text;
          deptDocToken = data.doc_token;
          docFileStatus.textContent = '✅ ' + escapeHtml(data.filename) + '에서 텍스트를 추출했습니다 (' + data.text.length + '자). AI 분류를 시작합니다.';
          if (!state.deptId || !state.selectedDeptSetId) {
            docFileStatus.textContent += ' 상단에서 부서와 담당 지표셋을 먼저 선택하세요.';
            return;
          }
          deptClassifyState = { matchLevel: 'goal', goalNo: null, targetNo: null };
          runDeptClassify('document', data.text, document.getElementById('sub-classify-method').value);
        })
        .catch(function (err) {
          docFileStatus.textContent = '⚠️ ' + err.message;
        });
    }
    docFileInput.addEventListener('change', function () {
      if (docFileInput.files.length) extractDocument(docFileInput.files[0]);
    });
    var dropzone = document.getElementById('dept-doc-dropzone');
    if (!dropzone) return;
    document.addEventListener('dragover', function (event) {
      if (event.dataTransfer) event.preventDefault();
    });
    document.addEventListener('drop', function (event) {
      if (!dropzone.contains(event.target)) event.preventDefault();
    });
    ['dragenter', 'dragover'].forEach(function (eventName) {
      dropzone.addEventListener(eventName, function (event) {
        event.preventDefault();
        event.stopPropagation();
        if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
        dropzone.classList.add('is-dragover');
      });
    });
    ['dragleave', 'drop'].forEach(function (eventName) {
      dropzone.addEventListener(eventName, function (event) {
        event.preventDefault();
        event.stopPropagation();
        dropzone.classList.remove('is-dragover');
      });
    });
    dropzone.addEventListener('dragend', function () {
      dropzone.classList.remove('is-dragover');
    });
    dropzone.addEventListener('drop', function (event) {
      var files = event.dataTransfer && event.dataTransfer.files;
      if (!files || !files.length) return;
      var file = files[0];
      try {
        var dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        docFileInput.files = dataTransfer.files;
      } catch (error) {
        // 일부 브라우저는 보안상 파일 입력값 대입을 막으므로 추출은 계속 진행한다.
      }
      extractDocument(file);
    });
    document.getElementById('sub-text').addEventListener('paste', function (event) {
      var items = event.clipboardData && event.clipboardData.items;
      if (!items) return;
      for (var i = 0; i < items.length; i++) {
        if (items[i].type.indexOf('image/') === 0) {
          event.preventDefault();
          extractDocument(items[i].getAsFile());
          break;
        }
      }
    });

    document.getElementById('submit-form').addEventListener('submit', function (e) {
      e.preventDefault();
      if (!state.deptId || !state.selectedDeptSetId) {
        alert('상단에서 부서와 담당 지표셋을 먼저 선택하세요.');
        return;
      }
      var classifyMethod = document.getElementById('sub-classify-method').value;
      var kind = kindSelect.value;
      var rawText = document.getElementById('sub-text').value;
      if (kind === 'quant') {
        var qv = document.getElementById('sub-quant-value').value;
        var qu = document.getElementById('sub-quant-unit').value;
        rawText = (qv + ' ' + qu).trim();
      }

      deptClassifyState = { matchLevel: 'goal', goalNo: null, targetNo: null };
      runDeptClassify(kind, rawText, classifyMethod);
    });
  }

  function syntheticContext() {
    if (!state.deptId || !state.selectedDeptSetId) {
      window.alert('상단에서 부서와 담당 지표셋을 먼저 선택하세요.');
      return null;
    }
    return { deptId: state.deptId, setId: state.selectedDeptSetId };
  }

  function showSyntheticOutput(data) {
    var output = document.getElementById('synthetic-test-output');
    output.classList.remove('d-none');
    output.textContent = JSON.stringify(data, null, 2);
  }

  function initSyntheticTestWidget() {
    var generateBtn = document.getElementById('synthetic-generate-btn');
    if (!generateBtn) return;
    var evaluateBtn = document.getElementById('synthetic-evaluate-btn');
    var viewDataBtn = document.getElementById('synthetic-view-data-btn');
    var viewResultBtn = document.getElementById('synthetic-view-result-btn');
    var status = document.getElementById('synthetic-test-status');

    generateBtn.addEventListener('click', function () {
      var context = syntheticContext();
      if (!context) return;
      var fd = new FormData();
      fd.append('dept_id', context.deptId);
      fd.append('set_id', context.setId);
      generateBtn.disabled = true;
      status.textContent = '⏳ 목표 1·2 합성데이터 생성 중…';
      apiForm('/api/w/dept-synthetic/generate', fd)
        .then(function (data) {
          status.textContent = '✅ 합성데이터 ' + data.count + '건 생성 완료: ' + data.filename;
          showSyntheticOutput(data);
        })
        .catch(function (err) { status.textContent = '⚠️ 생성 실패: ' + err.message; })
        .finally(function () { generateBtn.disabled = false; });
    });

    evaluateBtn.addEventListener('click', function () {
      var context = syntheticContext();
      if (!context) return;
      var fd = new FormData();
      fd.append('dept_id', context.deptId);
      fd.append('set_id', context.setId);
      evaluateBtn.disabled = true;
      status.textContent = '⏳ Claude로 목표 1·2 분류 평가 중…';
      apiForm('/api/w/dept-synthetic/evaluate', fd)
        .then(function (data) {
          status.textContent = data.warning ? '⚠️ ' + data.summary + ' ' + data.warning : '✅ ' + data.summary;
          showSyntheticOutput(data);
        })
        .catch(function (err) { status.textContent = '⚠️ 평가 실패: ' + err.message; })
        .finally(function () { evaluateBtn.disabled = false; });
    });

    viewDataBtn.addEventListener('click', function () {
      var context = syntheticContext();
      if (!context) return;
      status.textContent = '⏳ 합성데이터 조회 중…';
      apiGet('/api/w/dept-synthetic/data?dept_id=' + context.deptId + '&set_id=' + context.setId)
        .then(function (data) { status.textContent = '✅ 합성데이터 조회 완료'; showSyntheticOutput(data); })
        .catch(function (err) { status.textContent = '⚠️ 조회 실패: ' + err.message; });
    });

    viewResultBtn.addEventListener('click', function () {
      var context = syntheticContext();
      if (!context) return;
      status.textContent = '⏳ 평가결과 조회 중…';
      apiGet('/api/w/dept-synthetic/result?dept_id=' + context.deptId + '&set_id=' + context.setId)
        .then(function (data) { status.textContent = '✅ 평가결과 조회 완료: ' + data.summary; showSyntheticOutput(data); })
        .catch(function (err) { status.textContent = '⚠️ 조회 실패: ' + err.message; });
    });
  }

  function runDeptClassify(kind, rawText, classifyMethod) {
    var fd = new FormData();
    fd.append('dept_id', state.deptId);
    fd.append('set_id', state.selectedDeptSetId);
    fd.append('kind', kind);
    fd.append('raw_text', rawText);
    fd.append('classify_method', classifyMethod);
    fd.append('match_level', deptClassifyState.matchLevel);
    if (deptClassifyState.goalNo != null) fd.append('goal_no', deptClassifyState.goalNo);
    if (deptClassifyState.targetNo != null) fd.append('target_no', deptClassifyState.targetNo);

    var statusEl = document.getElementById('sub-status');
    statusEl.textContent = classifyMethod === 'claude'
      ? '⏳ Claude로 분류 중… (' + MATCH_LEVEL_LABEL[deptClassifyState.matchLevel] + ' 기준)'
      : '⏳ AI 분류 중… (' + MATCH_LEVEL_LABEL[deptClassifyState.matchLevel] + ' 기준)';

    apiForm('/api/w/dept-upload/classify', fd)
      .then(function (data) {
        statusEl.textContent = '✅ 분류 완료';
        renderAiResult(data, { kind: kind, rawText: rawText, classifyMethod: classifyMethod });
      })
      .catch(function (err) {
        statusEl.textContent = '⚠️ 오류: ' + err.message;
      });
  }

  var MATCH_LEVEL_LABEL = { goal: '목표', target: '세부목표', indicator: '지표번호' };
  var MATCH_LEVEL_NEXT_LABEL = { goal: '세부목표', target: '지표번호' };

  function renderAiResult(data, submitCtx) {
    var box = document.getElementById('ai-result-box');
    box.classList.remove('d-none');

    var levelLabel = MATCH_LEVEL_LABEL[data.ai_match_level] || data.ai_match_level || '—';
    var scopeParts = [];
    if (data.ai_matched_goal_no != null) scopeParts.push('목표 ' + data.ai_matched_goal_no);
    if (data.ai_matched_target_no) scopeParts.push('세부목표 ' + data.ai_matched_target_no);
    var scopeText = scopeParts.length ? scopeParts.join(' · ') : '—';

    var methodLabel = data.ai_classify_method === 'claude' ? 'Claude' : '임베딩 유사도';
    var scoreText = data.ai_similarity != null ? ' <span class="text-muted">(유사도 ' + data.ai_similarity + ')</span>' : '';

    var html = '';
    if (data.ai_matches && data.ai_matches.length >= 2) {
      // 유사도 0.8 이상 후보가 2개 이상 -> 모두 점수와 함께 추천, 각각 저장 가능
      var itemsHtml = data.ai_matches.map(function (m) {
        var label = (m.indicator_no ? escapeHtml(m.indicator_no) + ' ' : '') + escapeHtml(m.indicator_text || ('지표 ID ' + m.indicator_id));
        var similarity = m.similarity != null ? ' · 유사도 ' + m.similarity : '';
        return '<li>' + label + ' <span class="text-muted">(관련성: ' + escapeHtml(m.relevance || '관련성 상당') + similarity + ')</span></li>';
      }).join('');
      html =
        '<p class="mb-1"><strong>🤖 AI 추천 지표 ' + data.ai_matches.length + '건 (' + escapeHtml(methodLabel) + ', 유사도 0.8 이상 모두 추천):</strong></p>' +
        '<ul class="mb-1">' + itemsHtml + '</ul>' +
        '<p class="mb-1"><strong>분류 단계:</strong> <span class="badge-status">' + escapeHtml(levelLabel) + ' 기준</span> · ' + escapeHtml(scopeText) + '</p>' +
        '<p class="mb-2"><strong>요약:</strong> ' + escapeHtml(data.ai_summary) + '</p>';
    } else if (data.ai_matched_indicator_id != null) {
      var indicatorLabel = (data.ai_matched_indicator_no ? escapeHtml(data.ai_matched_indicator_no) + ' ' : '') +
        escapeHtml(data.ai_matched_indicator_text || ('지표 ID ' + data.ai_matched_indicator_id));
      html =
        '<p class="mb-1"><strong>🤖 AI 추천 지표 (' + escapeHtml(methodLabel) + '):</strong> ' + indicatorLabel + scoreText +
        '</p>' +
        '<p class="mb-1"><strong>관련성:</strong> ' + escapeHtml(data.ai_relevance || '관련성 상당') + '</p>' +
        '<p class="mb-1"><strong>분류 단계:</strong> <span class="badge-status">' + escapeHtml(levelLabel) + ' 기준</span> · ' + escapeHtml(scopeText) + '</p>' +
        '<p class="mb-2"><strong>요약:</strong> ' + escapeHtml(data.ai_summary) + '</p>';
    } else {
      html =
        '<p class="mb-1 text-muted">선택한 시트의 지표 중 관련 있는 항목을 찾지 못했습니다. (텍스트가 비어 있거나 관련성이 낮음)</p>' +
        '<p class="mb-2"><strong>요약:</strong> ' + escapeHtml(data.ai_summary || '') + '</p>';
    }

    var nextLabel = MATCH_LEVEL_NEXT_LABEL[data.ai_match_level];
    if (nextLabel && data.ai_matched_indicator_id != null && submitCtx) {
      html += '<button type="button" id="ai-refine-btn" class="btn btn-outline-primary btn-sm">🔎 세분류 보기 (' + nextLabel + ' 기준으로 재분류)</button>';
    }
    html += '<div id="ai-save-status" class="small text-muted mt-2"></div>';

    box.innerHTML = html;

    var refineBtn = document.getElementById('ai-refine-btn');
    if (refineBtn && submitCtx) {
      refineBtn.addEventListener('click', function () {
        refineBtn.disabled = true;
        refineBtn.textContent = '⏳ 재분류 중…';
        deptClassifyState = {
          matchLevel: nextLabel === '세부목표' ? 'target' : 'indicator',
          goalNo: data.ai_matched_goal_no,
          targetNo: data.ai_matched_target_no,
        };
        runDeptClassify(submitCtx.kind, submitCtx.rawText, submitCtx.classifyMethod);
      });
    }

    if (deptDocToken && submitCtx && submitCtx.kind === 'document' && data.ai_matches && data.ai_matches.length) {
      var saveFd = new FormData();
      saveFd.append('doc_token', deptDocToken);
      saveFd.append('indicator_matches', JSON.stringify(data.ai_matches));
      saveFd.append('classify_method', data.ai_classify_method || '');
      saveFd.append('document_text', submitCtx.rawText || '');
      saveFd.append('summary', data.ai_summary || '');
      var saveStatus = document.getElementById('ai-save-status');
      saveStatus.textContent = '⏳ 지표별 원본 PDF와 요약 파일 저장 중…';
      apiForm('/api/w/dept-upload/save-file', saveFd)
        .then(function (result) {
          saveStatus.textContent = '✅ 지표별 원본 PDF와 요약 MD 저장 완료: ' + result.saved_filenames.join(', ') + ' (uploads2/)';
        })
        .catch(function (err) {
          saveStatus.textContent = '⚠️ 파일 저장 실패: ' + err.message;
        });
    }
  }

  // ═══ ④ 검토 · 승인 ═══════════════════════════════════════════════
  function loadReviewList() {
    var params = new URLSearchParams();
    if (state.role === 'dept_staff' || state.role === 'dept_manager') {
      if (state.deptId) params.set('dept_id', state.deptId);
    }
    apiGet('/api/w/submissions?' + params.toString()).then(function (data) {
      renderReviewList(data.submissions || []);
    });
  }

  // 부서관리자/부서담당자 공통: 부서를 선택하면 그 부서가 담당하는 지표(목표/세부목표/지표번호)를 지표셋별로 조회.
  // selectId/tableId를 매개변수로 받아 "② 검토·승인"(부서관리자)과 "① 제출·AI분류"(부서담당자) 양쪽 화면에서 재사용한다.
  var REVIEW_INDICATOR_UI_IDS = ['review-set-select', 'submit-review-set-select'];

  function loadReviewIndicatorSets(deptId, selectId) {
    var selectIds = selectId ? [selectId] : REVIEW_INDICATOR_UI_IDS;
    selectIds.forEach(function (id) {
      var sel = document.getElementById(id);
      if (!sel) return;
      var tableWrap = document.getElementById(id.replace('set-select', 'indicator-table'));
      if (!deptId) {
        sel.innerHTML = '<option value="">부서를 먼저 선택하세요</option>';
        if (tableWrap) tableWrap.innerHTML = '';
        return;
      }
      sel.innerHTML = '<option value="">불러오는 중…</option>';
      if (tableWrap) tableWrap.innerHTML = '';
      apiGet('/api/w/departments/' + deptId + '/indicator-sets').then(function (data) {
        var sets = data.sets || [];
        if (!sets.length) {
          sel.innerHTML = '<option value="">(이 부서가 담당하는 지표가 있는 지표셋이 없습니다)</option>';
          return;
        }
        // sets는 서버에서 최신순(id DESC)으로 내려오므로, 맨 앞(가장 최근 업로드)을 기본 선택한다.
        sel.innerHTML = '';
        sets.forEach(function (s, idx) {
          var opt = document.createElement('option');
          opt.value = s.id;
          opt.textContent = s.org_name + ' (' + s.reference_set + ' 기준 · 담당 지표 ' + s.indicator_count + '건)';
          if (idx === 0) opt.selected = true;
          sel.appendChild(opt);
        });
        sel.dispatchEvent(new Event('change'));
      });
    });
  }

  function renderReviewIndicatorTable(setId, deptId, tableId) {
    var wrap = document.getElementById(tableId || 'review-indicator-table');
    if (!wrap) return;
    if (!setId || !deptId) { wrap.innerHTML = ''; return; }
    wrap.innerHTML = '<p class="text-muted small mb-0">⏳ 불러오는 중…</p>';
    apiGet('/api/w/indicator-sets/' + setId + '?dept_id=' + deptId).then(function (data) {
      var indicators = data.indicators || [];
      if (!indicators.length) {
        wrap.innerHTML = '<p class="text-muted small mb-0">이 부서가 담당하는 지표가 없습니다.</p>';
        return;
      }
      var html = '<table class="wf-table"><thead><tr>' +
        '<th>목표</th><th>세부목표</th><th>지표번호</th><th>지표</th><th>담당부서</th>' +
        '</tr></thead><tbody>';
      indicators.forEach(function (ind) {
        var deptNames = ind.dept_names && ind.dept_names.length
          ? ind.dept_names.map(escapeHtml).join(', ')
          : '<span class="text-muted">미배정</span>';
        html += '<tr>' +
          '<td>' + (ind.goal_no != null ? ind.goal_no : '—') + (ind.goal_name ? ' (' + escapeHtml(ind.goal_name) + ')' : '') + '</td>' +
          '<td>' + escapeHtml(ind.target_no || '—') + (ind.target_name ? ' (' + escapeHtml(ind.target_name) + ')' : '') + '</td>' +
          '<td>' + escapeHtml(ind.indicator_no || '—') + '</td>' +
          '<td>' + escapeHtml(ind.indicator || '—') + '</td>' +
          '<td>' + deptNames + '</td>' +
          '</tr>';
      });
      html += '</tbody></table>';
      wrap.innerHTML = html;
    });
  }

  function renderReviewList(subs) {
    var wrap = document.getElementById('review-list');
    if (!subs.length) {
      wrap.innerHTML = '<p class="text-muted small mb-0">표시할 제출물이 없습니다. (부서를 먼저 선택하세요)</p>';
      return;
    }
    wrap.innerHTML = '';
    subs.forEach(function (s) {
      var item = document.createElement('div');
      item.className = 'wf-item';
      item.style.flexDirection = 'column';
      item.style.alignItems = 'stretch';

      var canReview = state.role === 'dept_manager' && s.status === 'ai_classified';
      var canApprove = state.role === 'dept_manager' && s.status === 'staff_reviewed';

      var actionsHtml = '';
      if (canReview) {
        actionsHtml =
          '<textarea class="form-control form-control-sm mb-2 review-text" rows="3">' + escapeHtml(s.reviewed_text || s.ai_summary || '') + '</textarea>' +
          '<button type="button" class="btn btn-primary btn-sm review-confirm-btn" data-id="' + s.id + '">✏️ 검토 확정</button>';
      } else if (canApprove) {
        actionsHtml =
          '<p class="small mb-2"><strong>확정 내용:</strong> ' + escapeHtml(s.reviewed_text || '') + '</p>' +
          '<button type="button" class="btn btn-success btn-sm approve-btn" data-id="' + s.id + '">✅ 승인</button>';
      } else if (s.status === 'dept_approved') {
        actionsHtml = '<p class="small text-success mb-0">✅ 승인 완료 (' + escapeHtml(s.approved_by || '') + ', ' + fmtDate(s.approved_at) + ')</p>';
      } else {
        actionsHtml = '<p class="small text-muted mb-0">' + escapeHtml(s.reviewed_text || s.ai_summary || '') + '</p>';
      }

      item.innerHTML =
        '<div class="d-flex justify-content-between align-items-start flex-wrap gap-2 mb-2">' +
          '<div class="wf-item-main">' +
            '<div class="wf-item-title">' + escapeHtml(s.title) + ' <span class="badge-status ' + s.status + '">' + escapeHtml(s.status) + '</span></div>' +
            '<div class="wf-item-meta">' + escapeHtml(s.kind) + ' · ' + escapeHtml(deptNameById(s.dept_id)) + ' · ' + fmtDate(s.submitted_at) + '</div>' +
          '</div>' +
        '</div>' +
        '<div class="review-actions">' + actionsHtml + '</div>';

      wrap.appendChild(item);

      var confirmBtn = item.querySelector('.review-confirm-btn');
      if (confirmBtn) {
        confirmBtn.addEventListener('click', function () {
          var text = item.querySelector('.review-text').value;
          var fd = new FormData();
          fd.append('reviewed_text', text);
          fd.append('reviewed_by', '부서 관리자');
          apiForm('/api/w/submissions/' + s.id + '/review', fd).then(loadReviewList);
        });
      }
      var approveBtn = item.querySelector('.approve-btn');
      if (approveBtn) {
        approveBtn.addEventListener('click', function () {
          var fd = new FormData();
          fd.append('approved_by', '부서 관리자');
          apiForm('/api/w/submissions/' + s.id + '/approve', fd).then(loadReviewList);
        });
      }
    });
  }

  // ═══ ⑤ 기관 보고서 ═══════════════════════════════════════════════
  function loadApprovedList() {
    apiGet('/api/w/submissions?status=dept_approved').then(function (data) {
      renderApprovedList(data.submissions || []);
    });
  }

  function renderApprovedList(subs) {
    var wrap = document.getElementById('approved-list');
    if (!subs.length) {
      wrap.innerHTML = '<p class="text-muted small mb-0">승인 완료된 제출물이 없습니다.</p>';
      return;
    }
    wrap.innerHTML = '';
    subs.forEach(function (s) {
      var item = document.createElement('label');
      item.className = 'wf-item';
      item.innerHTML =
        '<div class="wf-item-main">' +
          '<input type="checkbox" class="form-check-input me-2 approved-check" value="' + s.id + '">' +
          '<span class="wf-item-title">' + escapeHtml(s.title) + '</span>' +
          '<div class="wf-item-meta">' + escapeHtml(deptNameById(s.dept_id)) + ' · 승인: ' + escapeHtml(s.approved_by || '') + '</div>' +
        '</div>';
      wrap.appendChild(item);
    });
  }

  function initReportTab() {
    document.getElementById('report-generate-btn').addEventListener('click', function () {
      var ids = Array.from(document.querySelectorAll('.approved-check:checked')).map(function (el) { return Number(el.value); });
      if (!ids.length) { alert('보고서에 포함할 항목을 선택하세요.'); return; }
      var title = document.getElementById('report-title').value || '기관 SDG 보고서';
      var fd = new FormData();
      fd.append('title', title);
      fd.append('submission_ids', JSON.stringify(ids));
      fd.append('created_by', '조직관리자');
      apiForm('/api/w/org-reports', fd).then(function (data) {
        document.getElementById('report-output-card').classList.remove('d-none');
        document.getElementById('report-output').textContent = data.content_md;
        loadReportList();
      });
    });
  }

  function loadReportList() {
    apiGet('/api/w/org-reports').then(function (data) {
      var wrap = document.getElementById('report-list');
      var reports = data.reports || [];
      if (!reports.length) {
        wrap.innerHTML = '<p class="text-muted small mb-0">생성된 보고서가 없습니다.</p>';
        return;
      }
      wrap.innerHTML = '';
      reports.forEach(function (r) {
        var item = document.createElement('div');
        item.className = 'wf-item';
        item.innerHTML =
          '<div class="wf-item-main">' +
            '<div class="wf-item-title">' + escapeHtml(r.title) + '</div>' +
            '<div class="wf-item-meta">' + escapeHtml(r.created_by) + ' · ' + fmtDate(r.created_at) + '</div>' +
          '</div>' +
          '<button type="button" class="btn btn-outline-secondary btn-sm view-report-btn" data-id="' + r.id + '">보기</button>';
        item.querySelector('.view-report-btn').addEventListener('click', function () {
          document.getElementById('report-output-card').classList.remove('d-none');
          document.getElementById('report-output').textContent = r.content_md;
          document.getElementById('report-output-card').scrollIntoView({ behavior: 'smooth' });
        });
        wrap.appendChild(item);
      });
    });
  }

  // ── 초기화 ──────────────────────────────────────────────────────────
  document.addEventListener('DOMContentLoaded', function () {
    // state.role 초기값은 role-btn-group의 실제 active 버튼과 항상 일치시킨다 (하드코딩된 값과의 불일치 방지)
    var activeRoleBtn = document.querySelector('#role-btn-group .role-btn.active') || document.querySelector('#role-btn-group .role-btn');
    state.role = activeRoleBtn.dataset.role;

    document.querySelectorAll('.wf-tab-btn[data-tab]').forEach(function (btn) {
      btn.addEventListener('click', function () { activateTab(btn.dataset.tab); });
    });

    document.querySelectorAll('#role-btn-group .role-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        if (btn.classList.contains('active')) return;
        document.querySelectorAll('#role-btn-group .role-btn').forEach(function (b) { b.classList.remove('active'); });
        btn.classList.add('active');
        state.role = btn.dataset.role;
        applyRoleVisibility();
        if (!state.departments.length) {
          // 초기 loadDepartments()가 아직 끝나기 전에 역할을 전환한 경우를 대비한 안전장치.
          loadDepartments();
        }
        if (state.role === 'org_admin') { loadIndicatorSets(); loadApprovedList(); loadReportList(); }
        if (state.role === 'dept_staff' || state.role === 'dept_manager') loadReviewList();
      });
    });

    document.getElementById('dept-select').addEventListener('change', function (e) {
      state.deptId = e.target.value ? Number(e.target.value) : null;
      loadReviewList();
      loadReviewIndicatorSets(state.deptId);
    });

    var reviewSetSelect = document.getElementById('review-set-select');
    if (reviewSetSelect) {
      reviewSetSelect.addEventListener('change', function (e) {
        renderReviewIndicatorTable(e.target.value, state.deptId, 'review-indicator-table');
      });
    }

    var submitReviewSetSelect = document.getElementById('submit-review-set-select');
    if (submitReviewSetSelect) {
      submitReviewSetSelect.addEventListener('change', function (e) {
        state.selectedDeptSetId = e.target.value ? Number(e.target.value) : null;
        renderReviewIndicatorTable(e.target.value, state.deptId, 'submit-review-indicator-table');
      });
    }

    initUploadForm();
    initAssignTab();
    initAssignViewTab();
    initSubmitTab();
    initReportTab();

    loadDepartments().then(function () {
      populateAssignViewDeptFilter();
      loadIndicatorSets();
      applyRoleVisibility();
    });
  });
})();
