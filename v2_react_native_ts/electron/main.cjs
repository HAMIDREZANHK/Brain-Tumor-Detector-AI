const { app, BrowserWindow, ipcMain, dialog } = require('electron');
const path = require('path');
const fs = require('fs');

function getModelPath() {
  if (app.isPackaged) {
    return path.join(process.resourcesPath, 'models', 'resnet34_transunet.onnx');
  }
  return path.join(__dirname, '..', 'public', 'models', 'resnet34_transunet.onnx');
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1360,
    height: 840,
    minWidth: 1024,
    minHeight: 700,
    title: 'سامانه هوشمند تشخیص تومور مغزی — نسخه ۲',
    backgroundColor: '#070d19',
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  const distIndex = path.join(__dirname, '..', 'dist', 'index.html');
  win.loadFile(distIndex);
}

ipcMain.handle('load-model-bytes', async () => {
  const modelPath = getModelPath();
  if (!fs.existsSync(modelPath)) {
    throw new Error(`Model file not found: ${modelPath}`);
  }
  const buf = await fs.promises.readFile(modelPath);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
});

ipcMain.handle('save-report-png', async (_event, dataUrl, defaultName) => {
  const { canceled, filePath } = await dialog.showSaveDialog({
    title: 'ذخیره تصویر گزارش تشخیص تومور',
    defaultPath: defaultName || 'tumor_report_v2.png',
    filters: [{ name: 'PNG Image', extensions: ['png'] }],
  });
  if (canceled || !filePath) return null;
  const base64 = dataUrl.replace(/^data:image\/png;base64,/, '');
  await fs.promises.writeFile(filePath, Buffer.from(base64, 'base64'));
  return filePath;
});

app.whenReady().then(() => {
  createWindow();
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
