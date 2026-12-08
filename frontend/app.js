/* ============================================================
   PERS — Personalized Education Recommendation System
   Frontend Controller (Vanilla ES6)
   ============================================================ */

// ---- State ----
let currentStudentId = null;
let currentStudentProfile = null;
let currentModel = 'mmgcn';
let modelComparisonData = null;
let categoriesPopulated = false;
let classificationChart = null;
let recommendationChart = null;
let currentModalCourse = null;

// This is the sole API URL configuration. A separately hosted frontend can set
// window.PERS_API_BASE_URL before loading this script.
const API_BASE_URL = (window.PERS_API_BASE_URL ||
  (window.location.protocol.startsWith('http') ? window.location.origin : 'http://127.0.0.1:8000')).replace(/\/$/, '');
const API_TIMEOUT_MS = 30000;

// ---- Utility Functions ----
function debounce(fn, delay) {
  let timer;
  return function (...args) {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), delay);
  };
}

function truncateText(text, maxLen) {
  if (!text) return '';
  return text.length > maxLen ? text.substring(0, maxLen) + '...' : text;
}

function getDifficultyClass(difficulty) {
  if (!difficulty) return 'beginner';
  const d = difficulty.toLowerCase();
  if (d.includes('advanced')) return 'advanced';
  if (d.includes('intermediate')) return 'intermediate';
  return 'beginner';
}

function formatPercent(val) {
  if (val === null || val === undefined) return '—';
  return Number(val).toFixed(1);
}

function apiUrl(path) {
  return path.startsWith('http') ? path : `${API_BASE_URL}${path.startsWith('/') ? '' : '/'}${path}`;
}

async function apiFetch(path) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), API_TIMEOUT_MS);
  try {
    const res = await fetch(apiUrl(path), { signal: controller.signal, headers: { Accept: 'application/json' } });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `Request failed with status ${res.status}.`);
    return body;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('The request timed out. Please try again.');
    throw error;
  } finally {
    window.clearTimeout(timeout);
  }
}

// ---- Page Titles ----
const PAGE_INFO = {
  dashboard: { title: 'Dashboard', subtitle: 'Overview of student learning analytics' },
  recommendations: { title: 'Recommendations', subtitle: 'AI-powered course recommendations by model' },
  comparison: { title: 'Model Comparison', subtitle: 'Side-by-side evaluation across all three models' },
  explorer: { title: 'Courses', subtitle: 'Browse and search the course catalog' },
  profile: { title: 'Students', subtitle: 'Student profile, activity, and interaction history' },
  about: { title: 'About', subtitle: 'System architecture and methodology' }
};

// ---- Navigation ----
function setupNavigation() {
  document.querySelectorAll('.nav-item[data-view]').forEach(item => {
    item.addEventListener('click', () => {
      const viewName = item.dataset.view;
      // Update nav active state
      document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
      item.classList.add('active');
      // Toggle views
      document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
      const target = document.getElementById(viewName + '-view');
      if (target) target.classList.add('active');
      // Update header
      const info = PAGE_INFO[viewName] || { title: viewName, subtitle: '' };
      document.getElementById('page-title').textContent = info.title;
      document.getElementById('page-subtitle').textContent = info.subtitle;
      // Lazy-load comparison data
      if (viewName === 'comparison' && !modelComparisonData) loadModelComparison();
      // Lazy-load courses
      if (viewName === 'explorer' && !categoriesPopulated) fetchCourses();
      // Close the mobile sidebar after a selection
      closeSidebar();
    });
  });
}

// ---- Mobile Sidebar Toggle ----
function openSidebar() {
  document.getElementById('sidebar').classList.add('open');
  document.getElementById('sidebar-overlay').classList.add('active');
}

function closeSidebar() {
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('sidebar-overlay').classList.remove('active');
}

function setupSidebarToggle() {
  const toggleBtn = document.getElementById('sidebar-toggle');
  const overlay = document.getElementById('sidebar-overlay');
  if (!toggleBtn || !overlay) return;
  toggleBtn.addEventListener('click', () => {
    const sidebar = document.getElementById('sidebar');
    sidebar.classList.contains('open') ? closeSidebar() : openSidebar();
  });
  overlay.addEventListener('click', closeSidebar);
}

// ---- Student Selector ----
async function loadStudents() {
  try {
    const students = await apiFetch('/api/students');
    const select = document.getElementById('student-select');
    select.innerHTML = '';
    students.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s.student_id;
      opt.textContent = `${s.student_id} — ${s.field} — ${s.primary_interest}`;
      select.appendChild(opt);
    });
    // Auto-select first
    if (students.length > 0) {
      select.value = students[0].student_id;
      selectStudent(students[0].student_id);
    }
  } catch (e) {
    console.error('Failed to load students:', e);
    document.getElementById('student-select').innerHTML = '<option>Students unavailable</option>';
  }
}

async function selectStudent(studentId) {
  if (!studentId) return;
  currentStudentId = studentId;
  try {
    currentStudentProfile = await apiFetch(`/api/students/${studentId}`);
    updateStatCards(currentStudentProfile.stats);
    updateProfileView(currentStudentProfile);
    loadDashboardRecommendations();
    // If recommendations view is active, refresh it too
    if (document.getElementById('recommendations-view').classList.contains('active')) {
      loadRecommendations(currentModel);
    }
  } catch (e) {
    console.error('Failed to load student profile:', e);
    document.getElementById('dashboard-recs').innerHTML = `<div class="error-banner">${escapeHtml(e.message)}</div>`;
  }
}

function setupStudentSelector() {
  document.getElementById('student-select').addEventListener('change', (e) => {
    selectStudent(e.target.value);
  });
}

// ---- Stat Cards ----
function updateStatCards(stats) {
  if (!stats) return;
  document.querySelector('#stat-interactions .stat-value').textContent = stats.total_interactions;
  document.querySelector('#stat-completed .stat-value').textContent = stats.completed_courses;
  document.querySelector('#stat-rating .stat-value').textContent = formatPercent(stats.avg_rating);
  document.querySelector('#stat-liked .stat-value').textContent = stats.liked_courses;
}

// ---- Dashboard Recommendations ----
async function loadDashboardRecommendations() {
  if (!currentStudentId) return;
  const container = document.getElementById('dashboard-recs');
  container.innerHTML = '<div class="loading-spinner"></div>';
  try {
    const data = await apiFetch(`/api/recommendations/${currentStudentId}?model=mmgcn&top_k=5&filter_interacted=true`);
    renderRecommendations(container, data.recommendations || []);
  } catch (e) {
    console.error('Failed to load dashboard recommendations:', e);
    container.innerHTML = `<div class="error-banner">${escapeHtml(e.message)}</div>`;
  }
}

// ---- Recommendations View ----
function setupModelTabs() {
  document.querySelectorAll('.model-tab[data-model]').forEach(tab => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.model-tab').forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      currentModel = tab.dataset.model;
      loadRecommendations(currentModel);
    });
  });
}

async function loadRecommendations(modelName) {
  if (!currentStudentId) return;
  const container = document.getElementById('recs-container');
  container.innerHTML = '<div class="loading-spinner"></div>';
  try {
    const data = await apiFetch(`/api/recommendations/${currentStudentId}?model=${modelName}&top_k=10&filter_interacted=true`);
    const recs = data.recommendations || [];
    renderRecommendations(container, Array.isArray(recs) ? recs : []);
  } catch (e) {
    console.error('Failed to load recommendations:', e);
    container.innerHTML = `<div class="error-banner">${escapeHtml(e.message)}</div>`;
  }
}

function renderRecommendations(container, recs) {
  if (!recs || recs.length === 0) {
    container.innerHTML = '<p class="no-data">No recommendations available for this student.</p>';
    return;
  }
  container.innerHTML = recs.map(rec => `
    <div class="rec-card" onclick="openCourseModal('${rec.course_id}')">
      <div class="rank-badge">#${rec.rank}</div>
      <div class="rec-info">
        <h4>${escapeHtml(rec.course_title)}</h4>
        <div class="rec-meta">
          <span class="badge">${escapeHtml(rec.category)}</span>
          <span class="difficulty-tag ${getDifficultyClass(rec.difficulty)}">${escapeHtml(rec.difficulty)}</span>
        </div>
        <p class="rec-description">${escapeHtml(truncateText(rec.description, 120))}</p>
        <div class="score-section">
          <div class="score-bar"><div class="score-fill" style="width:${Math.min(rec.score_percent, 100)}%"></div></div>
          <span class="score-label">${formatPercent(rec.score_percent)}% match</span>
        </div>
      </div>
    </div>
  `).join('');
}

function escapeHtml(text) {
  if (!text) return '';
  const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
  return String(text).replace(/[&<>"']/g, m => map[m]);
}

// ---- Model Comparison ----
async function loadModelComparison() {
  try {
    modelComparisonData = await apiFetch('/api/model-comparison');
    renderComparisonTables(modelComparisonData);
    renderComparisonCharts(modelComparisonData);
  } catch (e) {
    console.error('Failed to load model comparison:', e);
    document.getElementById('classification-tbody').innerHTML = `<tr><td colspan="5">${escapeHtml(e.message)}</td></tr>`;
    document.getElementById('recommendation-tbody').innerHTML = `<tr><td colspan="5">${escapeHtml(e.message)}</td></tr>`;
  }
}

function renderComparisonTables(data) {
  // Classification table (filter to models with classification data)
  const clsData = data.filter(m => m.accuracy !== null && m.accuracy !== undefined);
  const clsTbody = document.getElementById('classification-tbody');
  clsTbody.innerHTML = clsData.map(m => `
    <tr>
      <td><strong>${escapeHtml(m.model)}</strong></td>
      <td>${formatPercent(m.accuracy)}%</td>
      <td>${formatPercent(m.precision)}%</td>
      <td>${formatPercent(m.recall)}%</td>
      <td>${formatPercent(m.f1)}%</td>
    </tr>
  `).join('');

  // Recommendation table (all models and baselines)
  const recTbody = document.getElementById('recommendation-tbody');
  recTbody.innerHTML = data.map(m => `
    <tr>
      <td><strong>${escapeHtml(m.model)}</strong></td>
      <td>${formatPercent(m.precision_at_5)}%</td>
      <td>${formatPercent(m.recall_at_5)}%</td>
      <td>${formatPercent(m.ndcg_at_5)}%</td>
      <td>${formatPercent(m.hit_rate_at_5)}%</td>
    </tr>
  `).join('');
}

function renderComparisonCharts(data) {
  const clsData = data.filter(m => m.accuracy !== null && m.accuracy !== undefined);
  const palette = ['#4F46E5', '#6366F1', '#0F9D8A', '#10B981', '#B54708', '#F59E0B', '#64748B', '#94A3B8'];
  const chartOptions = {
    responsive: true,
    maintainAspectRatio: true,
    plugins: {
      legend: { labels: { color: '#475467', font: { family: "'Inter', sans-serif", size: 11 } } }
    },
    scales: {
      x: { ticks: { color: '#667085', font: { size: 10 } }, grid: { display: false } },
      y: { ticks: { color: '#667085', font: { size: 10 }, callback: v => v + '%' }, grid: { color: 'rgba(16,24,40,0.06)' }, beginAtZero: true }
    }
  };

  // Classification Chart
  if (classificationChart) classificationChart.destroy();
  const clsCtx = document.getElementById('classification-chart').getContext('2d');
  classificationChart = new Chart(clsCtx, {
    type: 'bar',
    data: {
      labels: ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
      datasets: clsData.map((m, i) => ({
        label: m.model,
        data: [m.accuracy, m.precision, m.recall, m.f1],
        backgroundColor: palette[i % palette.length],
        borderRadius: 4,
        barPercentage: 0.7
      }))
    },
    options: { ...chartOptions, plugins: { ...chartOptions.plugins, title: { display: true, text: 'Classification Metrics', color: '#101828', font: { size: 14, weight: '600', family: "'Inter', sans-serif" } } } }
  });

  // Recommendation Chart
  if (recommendationChart) recommendationChart.destroy();
  const recCtx = document.getElementById('recommendation-chart').getContext('2d');
  recommendationChart = new Chart(recCtx, {
    type: 'bar',
    data: {
      labels: ['Precision@5', 'Recall@5', 'NDCG@5', 'Hit Rate@5'],
      datasets: data.map((m, i) => ({
        label: m.model,
        data: [m.precision_at_5, m.recall_at_5, m.ndcg_at_5, m.hit_rate_at_5],
        backgroundColor: palette[i % palette.length],
        borderRadius: 4,
        barPercentage: 0.7
      }))
    },
    options: { ...chartOptions, plugins: { ...chartOptions.plugins, title: { display: true, text: 'Recommendation Metrics (@5)', color: '#101828', font: { size: 14, weight: '600', family: "'Inter', sans-serif" } } } }
  });
}

// ---- Course Explorer ----
async function fetchCourses() {
  const search = document.getElementById('course-search').value;
  const category = document.getElementById('category-filter').value;
  const difficulty = document.getElementById('difficulty-filter').value;

  const params = new URLSearchParams();
  if (search) params.set('search', search);
  if (category && category !== 'All') params.set('category', category);
  if (difficulty && difficulty !== 'All') params.set('difficulty', difficulty);

  const container = document.getElementById('courses-container');
  container.innerHTML = '<div class="loading-spinner"></div>';

  try {
    const courses = await apiFetch('/api/courses?' + params.toString());
    // Populate category filter once
    if (!categoriesPopulated && courses.length > 0) {
      const cats = [...new Set(courses.map(c => c.category))].sort();
      const catSelect = document.getElementById('category-filter');
      cats.forEach(cat => {
        const opt = document.createElement('option');
        opt.value = cat;
        opt.textContent = cat;
        catSelect.appendChild(opt);
      });
      categoriesPopulated = true;
    }
    renderCourses(container, courses);
  } catch (e) {
    console.error('Failed to load courses:', e);
    container.innerHTML = `<div class="error-banner">${escapeHtml(e.message)}</div>`;
  }
}

function renderCourses(container, courses) {
  if (!courses || courses.length === 0) {
    container.innerHTML = '<p class="no-data">No courses found matching your filters.</p>';
    return;
  }
  container.innerHTML = courses.map(c => `
    <div class="course-card" onclick="openCourseModal('${c.course_id}')">
      <div class="course-card-header">
        <h4>${escapeHtml(c.course_title)}</h4>
        <span class="difficulty-tag ${getDifficultyClass(c.difficulty)}">${escapeHtml(c.difficulty)}</span>
      </div>
      <span class="badge">${escapeHtml(c.category)}</span>
      <p class="course-description">${escapeHtml(truncateText(c.description, 150))}</p>
      <div class="media-indicators">
        ${c.has_video ? '<span class="media-indicator" title="Video available">🎬</span>' : ''}
        ${c.has_audio ? '<span class="media-indicator" title="Audio available">🎵</span>' : ''}
        ${c.has_script ? '<span class="media-indicator" title="Transcript available">📄</span>' : ''}
      </div>
    </div>
  `).join('');
}

function setupCourseFilters() {
  const debouncedSearch = debounce(fetchCourses, 300);
  document.getElementById('course-search').addEventListener('input', debouncedSearch);
  document.getElementById('category-filter').addEventListener('change', fetchCourses);
  document.getElementById('difficulty-filter').addEventListener('change', fetchCourses);
}

// ---- Course Detail Modal ----
async function openCourseModal(courseId) {
  try {
    currentModalCourse = await apiFetch(`/api/courses/${courseId}`);
    const modal = document.getElementById('course-modal');
    document.getElementById('modal-title').textContent = currentModalCourse.course_title;
    document.getElementById('modal-category').textContent = currentModalCourse.category;
    
    const diffEl = document.getElementById('modal-difficulty');
    diffEl.textContent = currentModalCourse.difficulty;
    diffEl.className = 'difficulty-tag ' + getDifficultyClass(currentModalCourse.difficulty);
    
    document.getElementById('modal-course-id').textContent = currentModalCourse.course_id;
    document.getElementById('modal-description').textContent = currentModalCourse.description;

    // Topics
    const topicsEl = document.getElementById('modal-topics');
    if (currentModalCourse.topics && String(currentModalCourse.topics).trim()) {
      topicsEl.innerHTML = String(currentModalCourse.topics).split(',').map(t =>
        `<span class="topic-badge">${escapeHtml(t.trim())}</span>`
      ).join('');
    } else {
      topicsEl.innerHTML = '';
    }

    // Reset media tabs
    document.querySelectorAll('.media-tab').forEach((t, i) => t.classList.toggle('active', i === 0));
    showMedia('video');

    modal.classList.add('active');
  } catch (e) {
    console.error('Failed to load course detail:', e);
  }
}

function showMedia(type) {
  const player = document.getElementById('media-player');
  if (!currentModalCourse) return;

  if (type === 'video') {
    if (currentModalCourse.has_video && currentModalCourse.video_url) {
      player.innerHTML = `<video controls preload="metadata" src="${apiUrl(currentModalCourse.video_url)}">Your browser does not support the video element.</video>`;
    } else {
      player.innerHTML = '<p class="no-data">Video not available for this course.</p>';
    }
  } else if (type === 'audio') {
    if (currentModalCourse.has_audio && currentModalCourse.audio_url) {
      player.innerHTML = `<audio controls preload="metadata" src="${apiUrl(currentModalCourse.audio_url)}">Your browser does not support the audio element.</audio>`;
    } else {
      player.innerHTML = '<p class="no-data">Audio not available for this course.</p>';
    }
  } else if (type === 'script') {
    if (currentModalCourse.has_script && currentModalCourse.script_text) {
      player.innerHTML = `<div class="script-viewer"><pre>${escapeHtml(currentModalCourse.script_text)}</pre></div>`;
    } else {
      player.innerHTML = '<p class="no-data">Transcript not available for this course.</p>';
    }
  }
}

function setupModal() {
  // Close button
  document.getElementById('modal-close').addEventListener('click', () => {
    document.getElementById('course-modal').classList.remove('active');
    currentModalCourse = null;
  });
  // Click overlay to close
  document.getElementById('course-modal').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) {
      e.currentTarget.classList.remove('active');
      currentModalCourse = null;
    }
  });
  // Media tabs
  document.querySelectorAll('.media-tab[data-media]').forEach(tab => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.media-tab').forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      showMedia(tab.dataset.media);
    });
  });
}

// ---- Student Profile ----
function updateProfileView(profile) {
  if (!profile) return;
  document.getElementById('profile-avatar').textContent = profile.student_id ? profile.student_id.charAt(0) : 'S';
  document.getElementById('profile-name').textContent = profile.student_id;
  document.getElementById('profile-field').textContent = profile.field || '—';
  document.getElementById('profile-education').textContent = profile.education_level || '—';
  document.getElementById('profile-primary').textContent = profile.primary_interest || '—';
  document.getElementById('profile-secondary').textContent = profile.secondary_interest || '—';
  document.getElementById('profile-difficulty').textContent = profile.preferred_difficulty || '—';
  document.getElementById('profile-strength').textContent = profile.interest_strength || '—';
  document.getElementById('profile-watch').textContent = profile.stats ? formatPercent(profile.stats.avg_watched_percent) + '%' : '—';

  // Interactions
  const list = document.getElementById('interactions-list');
  if (!profile.recent_interactions || profile.recent_interactions.length === 0) {
    list.innerHTML = '<p class="no-data">No interactions recorded.</p>';
    return;
  }
  list.innerHTML = profile.recent_interactions.map(int => `
    <div class="interaction-item">
      <div style="flex:1;min-width:0">
        <h5>${escapeHtml(int.course_title)}</h5>
        <div class="int-meta">
          <span class="badge">${escapeHtml(int.category)}</span>
          <span class="int-rating">${'★'.repeat(Math.round(int.rating))}${'☆'.repeat(5 - Math.round(int.rating))}</span>
          ${int.completed ? '<span class="int-completed">✓ Completed</span>' : ''}
          ${int.liked ? '<span style="color:var(--color-rose-light)">♥ Liked</span>' : ''}
        </div>
      </div>
      <div style="text-align:right">
        <div style="font-size:0.75rem;color:var(--text-muted);margin-bottom:4px">${formatPercent(int.watched_percent)}%</div>
        <div class="watch-bar"><div class="watch-fill" style="width:${Math.min(int.watched_percent, 100)}%"></div></div>
      </div>
    </div>
  `).join('');
}

// ---- Initialization ----
document.addEventListener('DOMContentLoaded', () => {
  setupNavigation();
  setupSidebarToggle();
  setupStudentSelector();
  setupModelTabs();
  setupCourseFilters();
  setupModal();
  loadStudents();
});
