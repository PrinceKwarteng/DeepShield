(() => {
  const input = document.querySelector('#audio_file');
  const zone = document.querySelector('#upload-zone');
  const form = document.querySelector('#detection-form');
  if (!input || !zone || !form) return;
  const details = document.querySelector('#file-details'); const empty = document.querySelector('#empty-state');
  const error = document.querySelector('#validation-error'); const name = document.querySelector('#file-name');
  const meta = document.querySelector('#file-meta'); const clear = document.querySelector('#clear-file');
  const duration = document.querySelector('#file-duration'); const fileFormat = document.querySelector('#file-format');
  const fileSize = document.querySelector('#file-size');
  const wrap = document.querySelector('#waveform-wrap'); const canvas = document.querySelector('#waveform');
  const button = document.querySelector('#scan-button'); const stages = [...document.querySelectorAll('#scan-pipeline li')];
  const status = document.querySelector('#scan-status'); const uploadTab = document.querySelector('#upload-tab');
  const recordTab = document.querySelector('#record-tab'); const uploadPanel = document.querySelector('#upload-panel');
  const recordPanel = document.querySelector('#record-panel'); const start = document.querySelector('#start-recording');
  const stop = document.querySelector('#stop-recording'); const again = document.querySelector('#record-again');
  const analyze = document.querySelector('#analyze-recording'); const idle = document.querySelector('#recording-idle');
  const active = document.querySelector('#recording-active'); const complete = document.querySelector('#recording-complete');
  const recordError = document.querySelector('#recording-error'); const timer = document.querySelector('#recording-timer');
  const liveCanvas = document.querySelector('#live-waveform'); const playback = document.querySelector('#recording-playback');
  let stream, recorder, chunks = [], audioContext, analyser, animationFrame, startedAt, timerInterval, recordingFile;
  let startingRecording = false; let liveValues; let liveSamples;
  const maxSeconds = 60;
  const format = n => n < 1024 ? `${n} bytes` : `${(n / 1024 / 1024).toFixed(2)} MB`;
  const setError = message => { error.textContent = message; error.classList.remove('d-none'); details.classList.add('d-none'); empty.classList.remove('d-none'); wrap.classList.add('d-none'); input.value = ''; };
  const setRecordError = message => { recordError.textContent = message; recordError.classList.remove('d-none'); };
  const clearRecordError = () => recordError.classList.add('d-none');
  const draw = file => {
    const reader = new FileReader();
    reader.onload = async () => {
      let context;
      try {
        context = new AudioContext();
        const audio = await context.decodeAudioData(reader.result);
        wrap.classList.remove('d-none');
        drawBuffer(canvas, audio.getChannelData(0));
        if (duration) {
          const seconds = Math.max(0, Math.round(audio.duration));
          duration.textContent = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
        }
      } catch {
        if (duration) duration.textContent = 'Unavailable';
        wrap.classList.add('d-none');
      } finally {
        if (context) await context.close().catch(() => {});
      }
    };
    reader.readAsArrayBuffer(file);
  };
  const drawBuffer = (target, data) => {
    const ctx = target.getContext('2d'); const ratio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(target.clientWidth * ratio)); const height = Math.round(112 * ratio);
    if (target.width !== width) target.width = width; if (target.height !== height) target.height = height;
    const step = Math.max(1, Math.ceil(data.length / width));
    ctx.clearRect(0, 0, width, height); ctx.strokeStyle = '#20d9f4'; ctx.lineWidth = 2 * ratio; ctx.beginPath();
    for (let x = 0; x < width; x++) { let min = 1, max = -1; for (let i = 0; i < step; i++) { const value = data[x * step + i] || 0; min = Math.min(min, value); max = Math.max(max, value); } ctx.moveTo(x, (1 + min) * height / 2); ctx.lineTo(x, (1 + max) * height / 2); }
    ctx.stroke();
  };
  const select = file => { if (!file) return; const wav = file.name.toLowerCase().endsWith('.wav') || ['audio/wav', 'audio/x-wav', 'audio/wave'].includes(file.type); if (!wav) { setError('Please choose a valid WAV audio file. Server-side validation will also verify the upload.'); return; } error.classList.add('d-none'); name.textContent = file.name; meta.textContent = `${file.type || 'audio/wav'} · ${format(file.size)}`; if (fileFormat) fileFormat.textContent = 'WAV'; if (fileSize) fileSize.textContent = format(file.size); if (duration) duration.textContent = 'Reading...'; empty.classList.add('d-none'); details.classList.remove('d-none'); status.textContent = 'WAV file selected and ready to submit.'; draw(file); };
  const setMode = mode => {
    const isRecord = mode === 'record';
    uploadTab.classList.toggle('active', !isRecord); uploadTab.setAttribute('aria-selected', String(!isRecord)); uploadTab.tabIndex = isRecord ? -1 : 0;
    recordTab.classList.toggle('active', isRecord); recordTab.setAttribute('aria-selected', String(isRecord)); recordTab.tabIndex = isRecord ? 0 : -1;
    uploadPanel.classList.toggle('d-none', isRecord); recordPanel.classList.toggle('d-none', !isRecord);
  };
  uploadTab.addEventListener('click', () => setMode('upload')); recordTab.addEventListener('click', () => setMode('record'));
  [uploadTab, recordTab].forEach((tab, index, tabs) => tab.addEventListener('keydown', event => {
    const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End']; if (!keys.includes(event.key)) return;
    event.preventDefault(); let target = index;
    if (event.key === 'ArrowLeft') target = (index - 1 + tabs.length) % tabs.length;
    if (event.key === 'ArrowRight') target = (index + 1) % tabs.length;
    if (event.key === 'Home') target = 0; if (event.key === 'End') target = tabs.length - 1;
    setMode(target === 0 ? 'upload' : 'record'); tabs[target].focus();
  }));
  setMode('upload');
  zone.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); } }); input.addEventListener('change', () => select(input.files[0]));
  ['dragenter', 'dragover'].forEach(type => zone.addEventListener(type, event => { event.preventDefault(); zone.classList.add('dragover'); })); ['dragleave', 'drop'].forEach(type => zone.addEventListener(type, event => { event.preventDefault(); zone.classList.remove('dragover'); }));
  zone.addEventListener('drop', event => { const file = event.dataTransfer.files[0]; if (file) { const transfer = new DataTransfer(); transfer.items.add(file); input.files = transfer.files; select(file); } });
  clear.addEventListener('click', () => { input.value = ''; details.classList.add('d-none'); empty.classList.remove('d-none'); wrap.classList.add('d-none'); status.textContent = 'Ready for a supported WAV file.'; });
  const stopTracks = () => {
    if (stream) stream.getTracks().forEach(track => track.stop()); stream = undefined;
    if (audioContext) audioContext.close().catch(() => {}); audioContext = undefined; analyser = undefined;
    if (animationFrame) cancelAnimationFrame(animationFrame); animationFrame = undefined;
    clearInterval(timerInterval); timerInterval = undefined; liveValues = undefined; liveSamples = undefined;
  };
  const updateTimer = () => { const seconds = Math.min(maxSeconds, Math.floor((Date.now() - startedAt) / 1000)); timer.textContent = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`; if (seconds >= maxSeconds && recorder?.state === 'recording') { status.textContent = 'Maximum recording duration reached. Finalizing your recording.'; recorder.stop(); } };
  const drawLive = () => {
    if (!analyser) return;
    if (!liveValues || liveValues.length !== analyser.fftSize) { liveValues = new Uint8Array(analyser.fftSize); liveSamples = new Float32Array(analyser.fftSize); }
    analyser.getByteTimeDomainData(liveValues);
    for (let index = 0; index < liveValues.length; index++) liveSamples[index] = (liveValues[index] - 128) / 128;
    drawBuffer(liveCanvas, liveSamples); animationFrame = requestAnimationFrame(drawLive);
  };
  const encodeWav = audioBuffer => { const samples = audioBuffer.getChannelData(0); const buffer = new ArrayBuffer(44 + samples.length * 2); const view = new DataView(buffer); const write = (offset, text) => [...text].forEach((character, index) => view.setUint8(offset + index, character.charCodeAt(0))); write(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); write(8, 'WAVE'); write(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, audioBuffer.sampleRate, true); view.setUint32(28, audioBuffer.sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true); write(36, 'data'); view.setUint32(40, samples.length * 2, true); let offset = 44; samples.forEach(sample => { view.setInt16(offset, Math.max(-1, Math.min(1, sample)) * 0x7fff, true); offset += 2; }); return new Blob([view], { type: 'audio/wav' }); };
  const finalizeRecording = async () => {
    active.classList.add('d-none'); stopTracks(); start.disabled = false;
    const raw = new Blob(chunks, { type: recorder?.mimeType || 'audio/webm' }); let context;
    try {
      context = new AudioContext(); const audio = await context.decodeAudioData(await raw.arrayBuffer());
      if (audio.duration < 1) throw new Error('Record at least one second of audio before analysis.');
      const wav = encodeWav(audio); recordingFile = new File([wav], `deepshield_recording_${Date.now()}.wav`, { type: 'audio/wav' });
      playback.src = URL.createObjectURL(recordingFile); complete.classList.remove('d-none');
      status.textContent = 'Recording converted locally to a valid WAV file. Review it, then choose Analyze voice.'; draw(recordingFile);
    } catch (exception) {
      idle.classList.remove('d-none'); setRecordError(exception.message || 'The browser could not convert this recording to WAV. Try recording again in a supported browser.'); status.textContent = 'Recording could not be prepared.';
    } finally {
      if (context) await context.close().catch(() => {});
    }
  };
  const startRecording = async () => {
    if (startingRecording || recorder?.state === 'recording') return;
    clearRecordError();
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) { setRecordError('This browser does not support secure microphone recording. Use a current Chromium, Firefox, or Safari browser, or upload a WAV file.'); return; }
    startingRecording = true; start.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const types = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/webm'].find(type => MediaRecorder.isTypeSupported(type));
      recorder = new MediaRecorder(stream, types ? { mimeType: types } : undefined); chunks = [];
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onstop = finalizeRecording;
      recorder.onerror = () => { stopTracks(); start.disabled = false; active.classList.add('d-none'); idle.classList.remove('d-none'); setRecordError('Recording stopped because of a microphone error. Please try again.'); };
      audioContext = new AudioContext(); analyser = audioContext.createAnalyser(); analyser.fftSize = 2048; audioContext.createMediaStreamSource(stream).connect(analyser);
      recorder.start(); idle.classList.add('d-none'); complete.classList.add('d-none'); active.classList.remove('d-none'); startedAt = Date.now(); updateTimer(); timerInterval = setInterval(updateTimer, 250); drawLive(); status.textContent = 'Microphone active. Recording is stored locally until you choose Analyze voice.';
    } catch (exception) {
      stopTracks(); start.disabled = false; active.classList.add('d-none'); idle.classList.remove('d-none');
      const denied = exception?.name === 'NotAllowedError' || exception?.name === 'SecurityError';
      setRecordError(denied ? 'Microphone permission was denied. Allow microphone access to record, or upload a WAV file instead.' : 'Unable to access the microphone. Check that it is connected and not in use by another application.');
    } finally {
      startingRecording = false;
    }
  };
  start.addEventListener('click', startRecording); stop.addEventListener('click', () => { if (recorder?.state === 'recording') recorder.stop(); }); again.addEventListener('click', () => { if (playback.src) URL.revokeObjectURL(playback.src); recordingFile = undefined; complete.classList.add('d-none'); idle.classList.remove('d-none'); timer.textContent = '00:00'; }); analyze.addEventListener('click', () => { if (!recordingFile) { setRecordError('Record a voice sample before analysis.'); return; } const transfer = new DataTransfer(); transfer.items.add(recordingFile); input.files = transfer.files; select(recordingFile); form.requestSubmit(); });
  form.addEventListener('submit', event => { if (!input.files[0]) { event.preventDefault(); setError('Select or record a WAV audio file before starting the scan.'); return; } button.disabled = true; button.querySelector('span').textContent = 'Submitting audio...'; status.textContent = 'Audio intake is in progress. Later stages remain pending until the server completes them.'; stages.forEach((stage, index) => { stage.classList.toggle('active', index === 0); stage.removeAttribute('aria-current'); }); stages[0]?.setAttribute('aria-current', 'step'); });
  window.addEventListener('beforeunload', stopTracks);
})();
