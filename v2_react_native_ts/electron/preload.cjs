const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronAPI', {
  loadModelBytes: () => ipcRenderer.invoke('load-model-bytes'),
  saveReportPng: (dataUrl, defaultName) => ipcRenderer.invoke('save-report-png', dataUrl, defaultName),
  platform: process.platform,
});
