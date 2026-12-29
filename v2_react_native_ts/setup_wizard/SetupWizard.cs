using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Win32;

namespace BrainTumorSetupV2
{
    static class Program
    {
        [STAThread]
        static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new SetupForm());
        }
    }

    public class SetupForm : Form
    {
        private TextBox txtPath;
        private CheckBox chkDesktop;
        private CheckBox chkStartMenu;
        private CheckBox chkVcRedist;
        private CheckBox chkLaunch;
        private ProgressBar progressBar;
        private Label lblStatus;
        private Button btnInstall;
        private Button btnBrowse;
        private Button btnClose;
        private bool isInstalled = false;
        private string installedExePath = "";

        public SetupForm()
        {
            Text = "نصاب سامانه هوشمند تشخیص تومور مغزی — نسخه ۲.۰";
            RightToLeft = RightToLeft.Yes;
            RightToLeftLayout = true;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(560, 442);
            BackColor = Color.FromArgb(7, 5, 15);
            ForeColor = Color.FromArgb(245, 243, 255);
            Font = new Font("Tahoma", 9.5f);

            var header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 96,
                BackColor = Color.FromArgb(18, 11, 36)
            };
            var accentLine = new Panel
            {
                Dock = DockStyle.Bottom,
                Height = 3,
                BackColor = Color.FromArgb(168, 85, 247)
            };
            header.Controls.Add(accentLine);

            // Developer Logo badge on the left (RTL right-to-left layout)
            var logoPanel = new Panel
            {
                Size = new Size(64, 64),
                Location = new Point(474, 15),
                BackColor = Color.White
            };
            var asm = Assembly.GetExecutingAssembly();
            using (Stream logoStream = asm.GetManifestResourceStream("logo.png"))
            {
                if (logoStream != null)
                {
                    var pic = new PictureBox
                    {
                        Dock = DockStyle.Fill,
                        Padding = new Padding(4),
                        SizeMode = PictureBoxSizeMode.Zoom,
                        Image = Image.FromStream(logoStream)
                    };
                    logoPanel.Controls.Add(pic);
                }
            }
            header.Controls.Add(logoPanel);

            var lblTitle = new Label
            {
                Text = "سامانه هوشمند تشخیص تومور مغزی از MRI",
                Font = new Font("Tahoma", 13f, FontStyle.Bold),
                ForeColor = Color.FromArgb(192, 132, 252),
                AutoSize = true,
                Location = new Point(20, 18)
            };
            var lblSub = new Label
            {
                Text = "نسخه ۲.۰  |  طراحی و توسعه داده شده توسط حمیدرضا نباتی حسن کیاده",
                Font = new Font("Tahoma", 8.5f),
                ForeColor = Color.FromArgb(196, 181, 253),
                AutoSize = true,
                Location = new Point(20, 52)
            };
            header.Controls.Add(lblTitle);
            header.Controls.Add(lblSub);
            Controls.Add(header);

            var lblDir = new Label
            {
                Text = "مسیر نصب نرم‌افزار:",
                AutoSize = true,
                Location = new Point(22, 112)
            };
            Controls.Add(lblDir);

            string defaultDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "BrainTumorDetector_v2"
            );
            txtPath = new TextBox
            {
                Text = defaultDir,
                RightToLeft = RightToLeft.No,
                Location = new Point(22, 138),
                Size = new Size(420, 26),
                BackColor = Color.FromArgb(24, 16, 46),
                ForeColor = Color.White,
                BorderStyle = BorderStyle.FixedSingle
            };
            Controls.Add(txtPath);

            btnBrowse = new Button
            {
                Text = "انتخاب...",
                Location = new Point(452, 136),
                Size = new Size(86, 28),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(88, 28, 135),
                ForeColor = Color.White
            };
            btnBrowse.Click += (s, e) =>
            {
                using (var dlg = new FolderBrowserDialog())
                {
                    dlg.SelectedPath = txtPath.Text;
                    if (dlg.ShowDialog() == DialogResult.OK)
                        txtPath.Text = Path.Combine(dlg.SelectedPath, "BrainTumorDetector_v2");
                }
            };
            Controls.Add(btnBrowse);

            chkDesktop = new CheckBox
            {
                Text = "ایجاد میانبر روی دسکتاپ (Desktop Shortcut)",
                Checked = true,
                AutoSize = true,
                Location = new Point(22, 182)
            };
            chkStartMenu = new CheckBox
            {
                Text = "ایجاد میانبر در منوی استارت ویندوز (Start Menu)",
                Checked = true,
                AutoSize = true,
                Location = new Point(22, 210)
            };
            chkVcRedist = new CheckBox
            {
                Text = "نصب خودکار پیش‌نیاز Microsoft Visual C++ (x64) در صورت نیاز",
                Checked = true,
                AutoSize = true,
                Location = new Point(22, 238)
            };
            chkLaunch = new CheckBox
            {
                Text = "اجرای خودکار نرم‌افزار پس از پایان نصب",
                Checked = true,
                AutoSize = true,
                Location = new Point(22, 266)
            };
            Controls.Add(chkDesktop);
            Controls.Add(chkStartMenu);
            Controls.Add(chkVcRedist);
            Controls.Add(chkLaunch);

            progressBar = new ProgressBar
            {
                Location = new Point(22, 308),
                Size = new Size(516, 22),
                Minimum = 0,
                Maximum = 100
            };
            Controls.Add(progressBar);

            lblStatus = new Label
            {
                Text = "آماده نصب است (نسخه ۶۴ بیتی). برای شروع روی «نصب نرم‌افزار» کلیک کنید.",
                AutoSize = false,
                Size = new Size(516, 28),
                Location = new Point(22, 336),
                ForeColor = Color.FromArgb(203, 213, 225)
            };
            Controls.Add(lblStatus);

            btnInstall = new Button
            {
                Text = "نصب نرم‌افزار",
                Location = new Point(22, 378),
                Size = new Size(150, 38),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(147, 51, 234),
                ForeColor = Color.White,
                Font = new Font("Tahoma", 10f, FontStyle.Bold)
            };
            btnInstall.Click += OnInstallClick;
            Controls.Add(btnInstall);

            btnClose = new Button
            {
                Text = "خروج",
                Location = new Point(438, 378),
                Size = new Size(100, 38),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(46, 26, 74),
                ForeColor = Color.White
            };
            btnClose.Click += (s, e) => Close();
            Controls.Add(btnClose);
        }

        private async void OnInstallClick(object sender, EventArgs e)
        {
            if (isInstalled)
            {
                if (chkLaunch.Checked && File.Exists(installedExePath))
                    Process.Start(installedExePath);
                Close();
                return;
            }

            string targetDir = txtPath.Text.Trim();
            if (string.IsNullOrEmpty(targetDir))
            {
                MessageBox.Show("لطفاً مسیر نصب معتبر وارد کنید.", "خطا", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            btnInstall.Enabled = false;
            btnBrowse.Enabled = false;
            txtPath.Enabled = false;
            lblStatus.Text = "در حال استخراج فایل‌ها و مدل هوش مصنوعی (لطفاً صبر کنید)...";

            try
            {
                if (chkVcRedist.Checked)
                {
                    lblStatus.Text = "بررسی و نصب پیش‌نیاز Microsoft Visual C++ (x64)...";
                    await Task.Run(() => EnsureVcRedistInstalled());
                }

                lblStatus.Text = "در حال استخراج فایل‌ها و مدل هوش مصنوعی (لطفاً صبر کنید)...";
                await Task.Run(() => ExtractPayload(targetDir));
                installedExePath = Path.Combine(targetDir, "BrainTumorDetector_v2.exe");

                if (chkDesktop.Checked)
                {
                    string desk = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                    CreateShortcut(Path.Combine(desk, "BrainTumorDetector v2.lnk"), installedExePath, targetDir);
                }
                if (chkStartMenu.Checked)
                {
                    string startDir = Path.Combine(
                        Environment.GetFolderPath(Environment.SpecialFolder.Programs),
                        "BrainTumorDetector v2"
                    );
                    Directory.CreateDirectory(startDir);
                    CreateShortcut(Path.Combine(startDir, "BrainTumorDetector v2.lnk"), installedExePath, targetDir);
                }

                WriteUninstallEntry(targetDir);

                progressBar.Value = 100;
                lblStatus.ForeColor = Color.FromArgb(110, 231, 183);
                lblStatus.Text = "نصب با موفقیت کامل شد! برای پایان و اجرا کلیک کنید.";
                isInstalled = true;
                btnInstall.Text = "پایان و اجرا";
                btnInstall.BackColor = Color.FromArgb(5, 150, 105);
                btnInstall.Enabled = true;
            }
            catch (Exception ex)
            {
                lblStatus.ForeColor = Color.FromArgb(252, 165, 165);
                lblStatus.Text = "خطا در نصب: " + ex.Message;
                btnInstall.Enabled = true;
                btnBrowse.Enabled = true;
                txtPath.Enabled = true;
            }
        }

        private static bool IsVcRedistX64Installed()
        {
            try
            {
                using (RegistryKey key = Registry.LocalMachine.OpenSubKey(
                    @"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"))
                {
                    if (key != null)
                    {
                        object installed = key.GetValue("Installed");
                        if (installed != null && Convert.ToInt32(installed) == 1)
                            return true;
                    }
                }
            }
            catch { }
            return false;
        }

        private void EnsureVcRedistInstalled()
        {
            if (IsVcRedistX64Installed())
            {
                Invoke((Action)(() => lblStatus.Text = "پیش‌نیاز Visual C++ (x64) از قبل روی سیستم نصب است."));
                return;
            }
            var asm = Assembly.GetExecutingAssembly();
            using (Stream s = asm.GetManifestResourceStream("vc_redist.x64.exe"))
            {
                if (s == null) return;
                string tmpPath = Path.Combine(Path.GetTempPath(), "BrainTumor_vc_redist_x64.exe");
                using (var fs = File.Create(tmpPath))
                {
                    s.CopyTo(fs);
                }
                try
                {
                    var psi = new ProcessStartInfo
                    {
                        FileName = tmpPath,
                        Arguments = "/install /quiet /norestart",
                        UseShellExecute = true,
                        Verb = "runas"
                    };
                    var p = Process.Start(psi);
                    if (p != null) p.WaitForExit();
                }
                catch
                {
                    // If user cancels UAC prompt, continue installing main application
                }
                finally
                {
                    try { File.Delete(tmpPath); } catch { }
                }
            }
        }

        private void ExtractPayload(string targetDir)
        {
            Directory.CreateDirectory(targetDir);
            var asm = Assembly.GetExecutingAssembly();
            using (Stream stream = asm.GetManifestResourceStream("payload.zip"))
            {
                if (stream == null)
                    throw new Exception("فایل فشرده بسته نصب یافت نشد.");

                using (var archive = new ZipArchive(stream, ZipArchiveMode.Read))
                {
                    int total = archive.Entries.Count;
                    int done = 0;
                    foreach (var entry in archive.Entries)
                    {
                        string destPath = Path.GetFullPath(Path.Combine(targetDir, entry.FullName));
                        if (string.IsNullOrEmpty(entry.Name))
                        {
                            Directory.CreateDirectory(destPath);
                        }
                        else
                        {
                            Directory.CreateDirectory(Path.GetDirectoryName(destPath));
                            entry.ExtractToFile(destPath, true);
                        }
                        done++;
                        if (done % 15 == 0 || done == total)
                        {
                            int pct = Math.Min(98, (int)((done * 98L) / Math.Max(1, total)));
                            Invoke((Action)(() => progressBar.Value = pct));
                        }
                    }
                }
            }
        }

        private static void CreateShortcut(string lnkPath, string targetExe, string workDir)
        {
            Type shellType = Type.GetTypeFromProgID("WScript.Shell");
            dynamic shell = Activator.CreateInstance(shellType);
            dynamic shortcut = shell.CreateShortcut(lnkPath);
            shortcut.TargetPath = targetExe;
            shortcut.WorkingDirectory = workDir;
            shortcut.Description = "سامانه هوشمند تشخیص تومور مغزی — نسخه ۲.۰";
            shortcut.Save();
        }

        private static void WriteUninstallEntry(string targetDir)
        {
            string uninstallBat = Path.Combine(targetDir, "Uninstall.bat");
            File.WriteAllText(uninstallBat,
                "@echo off\r\n" +
                "taskkill /F /IM BrainTumorDetector_v2.exe >nul 2>&1\r\n" +
                "del /Q \"%USERPROFILE%\\Desktop\\BrainTumorDetector v2.lnk\" >nul 2>&1\r\n" +
                "rmdir /S /Q \"%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\BrainTumorDetector v2\" >nul 2>&1\r\n" +
                "reg delete \"HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\BrainTumorDetector_v2\" /f >nul 2>&1\r\n" +
                "start /b \"\" cmd /c \"ping 127.0.0.1 -n 3 >nul & rmdir /S /Q \\\"" + targetDir + "\\\"\"\r\n"
            );

            using (RegistryKey key = Registry.CurrentUser.CreateSubKey(
                @"Software\Microsoft\Windows\CurrentVersion\Uninstall\BrainTumorDetector_v2"))
            {
                if (key != null)
                {
                    key.SetValue("DisplayName", "BrainTumorDetector v2 (تشخیص تومور مغزی)");
                    key.SetValue("DisplayVersion", "2.0.0");
                    key.SetValue("Publisher", "حمیدرضا نباتی حسن کیاده");
                    key.SetValue("InstallLocation", targetDir);
                    key.SetValue("UninstallString", "\"" + uninstallBat + "\"");
                    key.SetValue("NoModify", 1, RegistryValueKind.DWord);
                    key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
                }
            }
        }
    }
}
