from __future__ import annotations

import copy
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import uuid

from PIL import Image, ImageTk
from legion import __version__

from legion.adb import Adb, find_adb
from legion.config import load, save, data_dir, template_path, STEPS, resolve_template, assets, apply_catalog_roster, SNAKEBOG_IDS
from legion.engine import Runner, Control, Stopped, RunError
from legion.vision import normalized, matches, pixel_box
from legion.session import History,Session,duration,timer_seconds
from legion.log_view import LogView


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f'Mini Legion Runner {__version__}')
        self.geometry('600x900')
        self.minsize(560, 880)
        self.configure(bg='#141b26')
        self.cfg = load()
        self.history=History(data_dir()/'run-history.json')
        self.session=None;self.dashboard_window=None;self.last_dashboard_update=0.
        self.cfg['mode'] = 'Visual skull detection'
        self.setup_window = None
        self.log_view=LogView();self.info_window=None;self.info_box=None
        self.events = queue.Queue()
        self.busy = False
        self.running = False
        self.control = Control()
        self.adb = None
        self.picture = None
        self.mode = None
        self.recorded = []
        self.selection = None
        self.display_scale = 1
        self.photo = None
        self.teaching = False
        self.hotkeys = []
        self._style()
        self._build()
        self.log(f'Mini Legion Runner {__version__} ready.')
        if self.history.error:self.log(self.history.error)
        if '--smoke-test' not in sys.argv:
            self._hotkeys()
        self.after(100, self.poll)
        self.protocol('WM_DELETE_WINDOW', self.close)
        if '--smoke-test' not in sys.argv:
            self.after(400, self.find_devices)

    def _style(self):
        s = ttk.Style(self)
        s.theme_use('clam')
        s.configure('.', background='#1c2634', foreground='#edf3fb', font=('Segoe UI', 10))
        s.configure('TFrame', background='#141b26')
        s.configure('TLabel', background='#141b26')
        s.configure('TLabelframe', background='#141b26', bordercolor='#35445b')
        s.configure('TLabelframe.Label', background='#141b26', foreground='#8cc7ff')
        s.configure('TButton', padding=(10, 7), background='#30445b')
        s.map('TButton', background=[('active', '#41617e'), ('disabled', '#253040')])
        s.map('TCheckbutton', background=[('active', '#30445b'), ('disabled', '#1c2634')],
              foreground=[('disabled', '#8796aa'), ('active', '#edf3fb')])
        s.configure('TEntry', fieldbackground='#253247', foreground='white')
        s.configure('TCombobox', fieldbackground='#253247', foreground='white')
        s.map('TCombobox', fieldbackground=[('readonly', '#253247')], foreground=[('readonly', 'white')])
        s.configure('TSpinbox', fieldbackground='#253247', foreground='white')
        s.configure('Treeview',background='#1c2634',fieldbackground='#1c2634',foreground='#edf3fb',rowheight=25)
        s.configure('Treeview.Heading',background='#30445b',foreground='#edf3fb')
        s.map('Treeview',background=[('selected','#41617e')],foreground=[('selected','white')])
        s.configure('TNotebook',background='#141b26')
        s.configure('TNotebook.Tab',background='#253247',foreground='#edf3fb',padding=(10,6))
        s.map('TNotebook.Tab',background=[('selected','#41617e')])

    def _build(self):
        shell = ttk.Frame(self, padding=16)
        shell.pack(fill='both', expand=True)
        left = ttk.Frame(shell, width=475)
        left.pack(side='left', fill='both', expand=True)
        right = ttk.Frame(shell)
        self.control_panel, self.preview_panel = left, right
        ttk.Label(left, text='MINI LEGION RUNNER', font=('Segoe UI', 20, 'bold')).pack(anchor='w')
        ttk.Label(left, text='Dungeons • quests • fishing', foreground='#9eafc6').pack(anchor='w', pady=(2, 12))
        toolbar=ttk.Frame(left); toolbar.pack(fill='x',pady=(0,10))
        self.guide_button=ttk.Button(toolbar,text='Open guide',command=self.guide)
        self.guide_button.pack(side='left')
        self.preview_visible=tk.BooleanVar(value=False)
        ttk.Checkbutton(toolbar,text='Show game preview',variable=self.preview_visible,command=self.toggle_preview).pack(side='left',padx=12)
        connect = ttk.LabelFrame(left, text='1  LDPlayer connection (automatic)', padding=10)
        connect.pack(fill='x')
        self.adb_var = tk.StringVar(value=self.cfg.get('adb') or find_adb())
        line = ttk.Frame(connect); line.pack(fill='x')
        ttk.Entry(line, textvariable=self.adb_var, width=39).pack(side='left', fill='x', expand=True)
        ttk.Button(line, text='Browse', command=self.browse).pack(side='left', padx=(6, 0))
        line = ttk.Frame(connect); line.pack(fill='x', pady=(7, 0))
        self.device_var = tk.StringVar(value=self.cfg.get('serial', ''))
        self.device_box = ttk.Combobox(line, textvariable=self.device_var, width=21, state='readonly')
        self.device_box.pack(side='left')
        ttk.Button(line, text='Find devices', command=self.find_devices).pack(side='left', padx=6)
        ttk.Button(line, text='Capture', command=self.capture).pack(side='left')
        line = ttk.Frame(connect); line.pack(fill='x', pady=(7, 0))
        ttk.Label(line, text='Local ADB port').pack(side='left')
        self.port = tk.StringVar(value='5555')
        ttk.Entry(line, textvariable=self.port, width=7).pack(side='left', padx=6)
        ttk.Button(line, text='Connect port', command=self.connect_port).pack(side='left')
        line=ttk.Frame(left); line.pack(fill='x',pady=10)
        ttk.Button(line, text='Dungeon boss catalog', command=self.catalog).pack(side='left')
        ttk.Button(line, text='Setup', command=self.open_setup).pack(side='left',padx=6)
        ttk.Button(line,text='Dashboard & timer',command=self.open_dashboard).pack(side='left')
        run = ttk.LabelFrame(left, text='2  Choose the run', padding=10)
        run.pack(fill='x')
        mode_line=ttk.Frame(run);mode_line.pack(fill='x',pady=(0,8))
        ttk.Label(mode_line,text='Activity').pack(side='left')
        self.activity_var=tk.StringVar(value=self.cfg.get('activity','Dungeons'))
        self.activity_box=ttk.Combobox(mode_line,textvariable=self.activity_var,state='readonly',
                                     values=['Dungeons','Repeatable quests','Fishing'],width=24)
        self.activity_box.pack(side='left',padx=8)
        self.activity_box.bind('<<ComboboxSelected>>',lambda event:self.change_activity())
        self.dungeon_options=ttk.Frame(run)
        self.fishing_options=ttk.Frame(run)
        line=ttk.Frame(self.fishing_options);line.pack(fill='x')
        ttk.Label(line,text='Fishing attempts').pack(side='left')
        self.fishing_runs_var=tk.IntVar(value=self.cfg.get('fishing_runs',1))
        ttk.Spinbox(line,textvariable=self.fishing_runs_var,from_=0,to=9999,width=6).pack(side='left',padx=8)
        self.fishing_bait_var=tk.BooleanVar(value=self.cfg.get('fishing_bait',False))
        ttk.Checkbutton(self.fishing_options,text='Use owned bait after free attempts',variable=self.fishing_bait_var).pack(anchor='w',pady=6)
        ttk.Label(self.fishing_options,text='Open the pond you want and leave Raid unchecked.\nWaits for the fish near the middle of the green zone, pulls,\nconfirms the catch, then starts the next attempt.\n0 attempts = continue until stopped or free attempts run out.\nThe runner does not buy bait or change ponds.',wraplength=430).pack(anchor='w',pady=6)
        line=ttk.Frame(self.fishing_options);line.pack(fill='x',pady=6)
        ttk.Label(line,text='Input timing lead (ms)').pack(side='left')
        self.fishing_lead_var=tk.IntVar(value=self.cfg.get('fishing_lead_ms',25))
        ttk.Spinbox(line,textvariable=self.fishing_lead_var,from_=0,to=100,width=6).pack(side='left',padx=8)
        self.quest_options=ttk.Frame(run)
        line=ttk.Frame(self.quest_options);line.pack(fill='x')
        ttk.Label(line,text='Completed repeats').pack(side='left')
        self.quest_runs_var=tk.IntVar(value=self.cfg.get('quest_runs',1))
        ttk.Spinbox(line,textvariable=self.quest_runs_var,from_=0,to=9999,width=6).pack(side='left',padx=8)
        self.quest_teleport_var=tk.BooleanVar(value=self.cfg.get('quest_teleport',True))
        self.quest_teleport_check=ttk.Checkbutton(line,text='Use Teleport',variable=self.quest_teleport_var,command=self.toggle_quest_teleport)
        self.quest_teleport_check.pack(side='left',padx=(8,0))
        ttk.Label(self.quest_options,text='0 repeats = continue until you stop',foreground='#9eafc6').pack(anchor='w',pady=(3,8))
        ttk.Label(self.quest_options,text="Show one (Repeat) quest or Wolf's sorrow in the tracker or NPC list.\nUncheck Use Teleport to walk and ignore Teleport prompts.\nThe runner completes the quest, confirms rewards, and accepts it again.",wraplength=430).pack(anchor='w',pady=6)
        line=ttk.Frame(self.quest_options);line.pack(fill='x',pady=5)
        ttk.Label(line,text='Retry if progress stalls (seconds)').pack(side='left')
        self.quest_retry_var=tk.IntVar(value=self.cfg.get('quest_retry',90))
        ttk.Spinbox(line,textvariable=self.quest_retry_var,from_=30,to=7200,width=7).pack(side='left',padx=8)
        ttk.Label(self.quest_options,text='Main quests are ignored. Counts advance after verified rewards.\nDungeon avoidance does not run in quest mode.',wraplength=430,foreground='#9eafc6').pack(anchor='w',pady=6)
        run=self.dungeon_options
        {'Repeatable quests':self.quest_options,'Fishing':self.fishing_options}.get(self.activity_var.get(),self.dungeon_options).pack(fill='x')
        line = ttk.Frame(run); line.pack(fill='x')
        ttk.Label(line, text='Bosses').pack(side='left')
        self.boss_var = tk.IntVar(value=self.cfg['bosses'])
        ttk.Spinbox(line, textvariable=self.boss_var, from_=1, to=40, width=4).pack(side='left', padx=6)
        ttk.Label(line, text='Dungeons').pack(side='left', padx=(10, 4))
        self.runs_var = tk.IntVar(value=self.cfg['runs'])
        ttk.Spinbox(line, textvariable=self.runs_var, from_=0, to=9999, width=5).pack(side='left')
        self.avoid_var=tk.BooleanVar(value=self.cfg.get('avoidance_mode')=='Dodge')
        self.avoid_check=ttk.Checkbutton(line,text='Avoid damage',variable=self.avoid_var,command=self.toggle_avoidance)
        self.avoid_check.pack(side='left',padx=(12,0))
        self.clear_mobs_var=tk.BooleanVar(value=self.cfg.get('clear_mobs',False))
        ttk.Checkbutton(run,text='Clear mobs before boss (experimental)',variable=self.clear_mobs_var,
                        command=lambda: None if self.running else self.save_mob_option()).pack(anchor='w')
        ttk.Label(run, text='0 dungeons = repeat until you stop', foreground='#9eafc6').pack(anchor='w', pady=(3, 7))
        self.wait_mode = tk.StringVar(value=self.cfg['mode'])
        timing=ttk.Frame(run);timing.pack(fill='x')
        ttk.Combobox(timing, textvariable=self.wait_mode, state='readonly', width=26,
                     values=['Visual skull detection', 'Per-boss timers']).pack(side='left')
        ttk.Button(timing,text='Edit waits',command=self.edit_waits).pack(side='left',padx=8)
        ttk.Label(run, text='Timers use a fresh random min–max wait per boss.\nBoth modes verify the skull before advancing.', wraplength=430).pack(anchor='w', pady=6)
        line = ttk.Frame(run); line.pack(fill='x')
        ttk.Label(line, text='Visual timeout (seconds)').pack(side='left')
        self.max_var = tk.IntVar(value=self.cfg['max_wait'])
        ttk.Spinbox(line, textvariable=self.max_var, from_=10, to=7200, width=7).pack(side='left', padx=6)
        ttk.Button(line, text='More settings', command=self.settings).pack(side='left')
        buttons = ttk.Frame(left); buttons.pack(fill='x', pady=12)
        self.start_button = ttk.Button(buttons, text='▶  Start', command=self.start)
        self.start_button.pack(side='left', fill='x', expand=True)
        self.pause_button = ttk.Button(buttons, text='Pause · F8', command=self.pause)
        self.pause_button.pack(side='left', padx=6)
        ttk.Button(buttons, text='■ Stop · F9', command=self.stop).pack(side='left')
        self.status = tk.StringVar(value='Ready to connect. Nothing will run until you press Start.')
        ttk.Label(left, textvariable=self.status, foreground='#8cc7ff', wraplength=450).pack(anchor='w')
        self.quick_stats=tk.StringVar(value='Dashboard: no run started yet')
        ttk.Label(left,textvariable=self.quick_stats,foreground='#9eafc6',font=('Segoe UI',9),wraplength=500).pack(anchor='w',pady=(4,0))
        log_controls=ttk.Frame(left);log_controls.pack(fill='x',pady=(6,0))
        ttk.Label(log_controls,text='Run progress').pack(side='left')
        ttk.Button(log_controls,text='Clear',command=self.clear_log).pack(side='right')
        ttk.Button(log_controls,text='More info',command=self.more_info).pack(side='right',padx=6)
        self.log_box = self.make_log_box(left,height=5)
        self.instruction = tk.StringVar(value='Screenshot preview for calibration and recognition checks.\nIt is not a second game window. Dragging selects a region.')
        ttk.Label(right, textvariable=self.instruction, wraplength=480, foreground='#c2d4e9').pack(fill='x', pady=(0, 8))
        self.canvas = tk.Canvas(right, bg='#090e16', highlightthickness=1, highlightbackground='#35445b')
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<ButtonPress-1>', self.begin_selection)
        self.canvas.bind('<B1-Motion>', self.move_selection)
        self.canvas.bind('<ButtonRelease-1>', self.end_selection)
        self.canvas.bind('<Configure>', lambda e: self.render())
        footer = ttk.Frame(right); footer.pack(fill='x', pady=(7, 0))
        ttk.Button(footer, text='Scroll up', command=lambda: self.manual_scroll(False)).pack(side='left')
        ttk.Button(footer, text='Scroll down', command=lambda: self.manual_scroll(True)).pack(side='left', padx=6)
        self.accept_button = ttk.Button(footer, text='Save selection', command=self.accept)
        self.accept_button.pack(side='left')
        ttk.Button(footer, text='Cancel', command=self.cancel).pack(side='left', padx=6)

    def toggle_preview(self):
        if self.preview_visible.get():
            self.control.preview.set()
            self.compact_height=self.winfo_height()
            height=max(900,self.winfo_height())
            self.control_panel.pack_configure(fill='y',expand=False,padx=(0,14))
            self.preview_panel.pack(side='right',fill='both',expand=True)
            self.minsize(1040,880)
            self.geometry(f'1200x{height}')
        else:
            self.control.preview.clear()
            self.preview_panel.pack_forget()
            self.control_panel.pack_configure(fill='both',expand=True,padx=0)
            height=max(900,getattr(self,'compact_height',900))
            self.minsize(560,880)
            self.geometry(f'600x{height}')
        self.after_idle(self.render)

    def open_dashboard(self):
        if self.dashboard_window and self.dashboard_window.winfo_exists():
            self.dashboard_window.lift();return
        from legion.dashboard import Dashboard
        self.dashboard_window=Dashboard(self)

    def show_preview(self):
        if not self.preview_visible.get():
            self.preview_visible.set(True)
            self.toggle_preview()

    def make_log_box(self,parent,height):
        frame=ttk.Frame(parent);frame.pack(fill='both',expand=True,pady=(4,0))
        box=tk.Text(frame,height=height,width=55,bg='#0d131d',fg='#becde0',font=('Consolas',9),state='disabled',wrap='word')
        bar=ttk.Scrollbar(frame,command=box.yview);bar.pack(side='right',fill='y')
        box.configure(yscrollcommand=bar.set);box.pack(fill='both',expand=True)
        return box

    def append_log_line(self,box,line,limit):
        follow=box is self.log_box or box.yview()[1]>=.99
        box.configure(state='normal');box.insert('end',line+'\n')
        excess=int(box.index('end-1c').split('.')[0])-1-limit
        if excess>0:box.delete('1.0',f'{excess+1}.0')
        if follow:box.see('end')
        box.configure(state='disabled')

    def more_info(self):
        if self.info_window is not None and self.info_window.winfo_exists():
            self.info_window.lift();return
        self.info_window=tk.Toplevel(self);self.info_window.title('More info — run diagnostics')
        self.info_window.geometry('900x520');self.info_window.minsize(560,300)
        controls=ttk.Frame(self.info_window,padding=8);controls.pack(fill='x')
        ttk.Label(controls,text='Detailed checks and run messages. Clear empties the views; saved logs are kept.',wraplength=650).pack(side='left')
        ttk.Button(controls,text='Clear',command=self.clear_log).pack(side='right')
        self.info_box=self.make_log_box(self.info_window,height=20)
        self.info_box.configure(state='normal')
        self.info_box.insert('end','\n'.join(self.log_view.details)+'\n' if self.log_view.details else '')
        self.info_box.see('end');self.info_box.configure(state='disabled')

    def clear_log(self):
        self.log_view.clear()
        for box in (self.log_box,self.info_box):
            if box is not None and box.winfo_exists():
                box.configure(state='normal');box.delete('1.0','end');box.configure(state='disabled')

    def log(self, value, important=False):
        line=f'{time.strftime("%H:%M:%S")}  {value}'
        visible=self.log_view.append(value,line,important)
        if visible:self.append_log_line(self.log_box,line,500)
        if self.info_box is not None and self.info_box.winfo_exists():
            self.append_log_line(self.info_box,line,3000)
        with (data_dir()/'runner.log').open('a', encoding='utf-8') as f:
            f.write(line+'\n')
        return visible

    def async_job(self, work, done=None):
        if self.busy or self.running:
            return
        self.busy = True
        def worker():
            try:
                self.events.put(('done', (done, work())))
            except Exception as exc:
                self.events.put(('error', str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def get_adb(self):
        if not Path(self.adb_var.get()).is_file():
            raise ValueError('Select LDPlayer’s adb.exe using Browse.')
        return Adb(self.adb_var.get(), self.device_var.get())

    def browse(self):
        if self.running or self.busy: return
        p = filedialog.askopenfilename(title='Select LDPlayer adb.exe', filetypes=[('ADB', 'adb.exe')])
        if p: self.adb_var.set(p)

    def find_devices(self):
        try: adb = self.get_adb()
        except Exception as exc: return self.error(str(exc))
        def done(devices):
            self.device_box['values'] = devices
            if devices:
                if self.device_var.get() not in devices: self.device_var.set(devices[0])
                self.status.set('LDPlayer connected. Capturing the preview automatically…')
                self.capture()
            else:
                self.error('No device found. Enable LDPlayer ADB debugging with a local connection, then try Connect port.')
        self.async_job(adb.devices, done)

    def connect_port(self):
        try: adb, port = self.get_adb(), int(self.port.get())
        except Exception as exc: return self.error(str(exc))
        self.async_job(lambda: adb.connect_local(port), lambda value: (self.log(value.strip()), self.find_devices()))

    def capture(self):
        try: adb = self.get_adb()
        except Exception as exc: return self.error(str(exc))
        def captured(im):
            self.set_picture(im)
            self.status.set('LDPlayer connected. Preview ready.')
        self.async_job(lambda: normalized(adb.screenshot()), captured)

    def set_picture(self, im):
        self.picture = im
        self.selection = None
        self.render()

    def render(self):
        if self.picture is None or not self.preview_visible.get(): return
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.display_scale = min(w/self.picture.width, h/self.picture.height)
        size = (max(1, round(self.picture.width*self.display_scale)), max(1, round(self.picture.height*self.display_scale)))
        self.photo = ImageTk.PhotoImage(self.picture.resize(size, Image.Resampling.LANCZOS))
        self.canvas.delete('all'); self.canvas.create_image(0, 0, anchor='nw', image=self.photo)
        box = pixel_box(self.cfg['panel'], self.picture)
        self.canvas.create_rectangle(*(v*self.display_scale for v in box), outline='#48bfd5', width=2)
        if self.selection:
            self.canvas.create_rectangle(*(v*self.display_scale for v in self.selection), outline='#ffd36a', width=2, tags='selection')

    def image_xy(self, event):
        return (max(0, min(self.picture.width-1, event.x/self.display_scale)),
                max(0, min(self.picture.height-1, event.y/self.display_scale)))

    def begin_selection(self, event):
        if self.picture is None or self.running or self.busy or not self.mode: return
        self.drag_start = self.image_xy(event)
        self.selection = (*self.drag_start, *self.drag_start)

    def move_selection(self, event):
        if not self.selection or not self.mode or self.busy or self.running: return
        x, y = self.image_xy(event); x0, y0 = self.drag_start
        self.selection = (min(x,x0), min(y,y0), max(x,x0), max(y,y0))
        self.render()

    def end_selection(self, event):
        if self.mode in ('restart','anchor','boss-position') and self.picture is not None and not self.busy and not self.running:
            x, y = self.image_xy(event)
            self.selection = (max(0,x-60), max(0,y-22), min(self.picture.width,x+60), min(self.picture.height,y+22))
            self.tap_point = (x, y)
            self.render()

    def select_mode(self, mode):
        if self.running or self.busy: return
        if self.picture is None: return self.error('Capture the game first.')
        self.show_preview()
        self.mode, self.selection = mode, None
        self.accept_button.configure(text='Save selection')
        text = {'panel': 'Drag around ONLY the scrollable boss rows, below the DG Goal header. Include portraits and Go/skull markers.',
                'go': 'Drag tightly around the Go marker. A distinctive lower portion works if the top row is partly covered.',
                'skull': 'Drag tightly around the skull marker. A distinctive lower portion works if the top row is partly covered.'}
        self.instruction.set(text[mode])

    def open_setup(self):
        if self.running or self.busy:
            return self.error('Stop the run before changing setup.')
        if self.setup_window is not None and self.setup_window.winfo_exists():
            self.setup_window.lift()
            return
        window=tk.Toplevel(self)
        self.setup_window=window
        window.title('Setup')
        window.transient(self)
        window.resizable(False,False)
        body=ttk.Frame(window,padding=16); body.pack(fill='both',expand=True)
        def close():
            self.setup_window=None
            window.destroy()
        def choose(action):
            close()
            action()
        for label,action in [('Boss panel',lambda:self.select_mode('panel')),
                             ('Go icon',lambda:self.select_mode('go')),
                             ('Skull icon',lambda:self.select_mode('skull')),
                             ('Teach restart',self.teach_restart),
                             ('Check setup',self.check_setup),
                             ('Boss fight / escape positions',self.position_settings),
                             ('Avoidance',self.avoidance_settings)]:
            ttk.Button(body,text=label,width=24,command=lambda action=action:choose(action)).pack(fill='x',pady=4)
        ttk.Button(body,text='Close',command=close).pack(fill='x',pady=(12,0))
        window.protocol('WM_DELETE_WINDOW',close)

    def avoidance_settings(self):
        if self.running or self.busy: return
        window=tk.Toplevel(self); window.title('Avoidance'); window.resizable(False,False)
        window.transient(self)
        body=ttk.Frame(window,padding=16); body.pack(fill='both',expand=True)
        ttk.Label(body,text='Red warning areas · experimental',font=('Segoe UI',12,'bold')).pack(anchor='w')
        ttk.Label(body,text='Preview highlights warnings and suggested ground without moving.\nDodge checks visible party members and leaves extra room\nfor all five characters. Auto and ALTS AUTO are never clicked.',wraplength=425).pack(anchor='w',pady=10)
        mode=tk.StringVar(value=self.cfg.get('avoidance_mode','Off'))
        ttk.Combobox(body,textvariable=mode,state='readonly',values=['Off','Preview','Dodge'],width=27).pack(anchor='w')
        movement=tk.StringVar(value=self.cfg.get('avoidance_input','Joystick drag'))
        ttk.Label(body,text='Movement during avoidance').pack(anchor='w',pady=(10,0))
        ttk.Combobox(body,textvariable=movement,state='readonly',values=['Joystick drag','Ground taps'],width=27).pack(anchor='w')
        ttk.Label(body,text='Short joystick drags avoid selecting enemies by mistake.\nMapped routes follow verified walkable ground.',wraplength=425).pack(anchor='w')
        clearance=tk.IntVar(value=self.cfg.get('avoidance_party_radius',140))
        row=ttk.Frame(body); row.pack(fill='x',pady=(10,0))
        ttk.Label(row,text='Extra room for followers').pack(side='left')
        ttk.Spinbox(row,textvariable=clearance,from_=100,to=240,width=6).pack(side='left',padx=8)
        ttk.Label(body,text='Snakebog, Dim Mine, RageAbyss, Moonclaw and Labregan\nuse scenery-aligned walkable maps (Normal / Hero).\nMinimap coordinates help locate your character at map edges.\nOther maps use visual ground estimates; the picked character\nposition is the fallback. Full-party avoidance is experimental.',wraplength=425).pack(anchor='w',pady=10)
        def pick():
            if self.picture is None:
                return messagebox.showinfo('Avoidance','Capture the game first.',parent=window)
            self.mode='anchor'; self.selection=None
            self.show_preview(); self.accept_button.configure(text='Save character position')
            self.instruction.set('Click your character’s FEET in the preview, then Save character position. This does not tap the game.')
            window.destroy()
        ttk.Button(body,text='Pick character position',command=pick).pack(anchor='w')
        def finish():
            try:
                radius=clearance.get()
                if not 100<=radius<=240: raise ValueError()
            except (ValueError,tk.TclError):
                return messagebox.showerror('Avoidance','Use 100–240 for follower clearance.',parent=window)
            self.cfg.update(avoidance_mode=mode.get(),avoidance_party_radius=radius,avoidance_input=movement.get()); save(self.cfg)
            self.avoid_var.set(mode.get()=='Dodge')
            if mode.get()!='Off': self.show_preview()
            self.log(f'Avoidance: {mode.get()}. Applied to the next run.')
            window.destroy()
        ttk.Button(body,text='Save',command=finish).pack(anchor='e',pady=(12,0))

    def position_settings(self,dungeon=None,boss_index=None):
        if self.running or self.busy:return
        from legion.positions import map_key
        if dungeon is not None:self.position_edit_dungeon=dungeon
        else:self.position_edit_dungeon=None
        editing=copy.deepcopy(self.cfg)
        if dungeon is not None:editing.update(catalog_id=dungeon['id'],boss_names=[b['name'] for b in dungeon['bosses']],bosses=len(dungeon['bosses']))
        from legion.navigation import MAP_REFERENCES
        if map_key(editing) not in MAP_REFERENCES:
            return self.error('Saved map positions support RageAbyss, Snakebog, Dim Mine, Moonclaw and Labregan (Normal / Hero).')
        window=tk.Toplevel(self);window.title('Boss fight / escape positions');window.transient(self)
        body=ttk.Frame(window,padding=16);body.pack(fill='both',expand=True)
        ttk.Label(body,text='Choose two floor positions for each boss.',font=('Segoe UI',12,'bold')).pack(anchor='w')
        ttk.Label(body,text='Optional override: normally the runner learns the Go approach\nand retreats three seconds or farther back along that route.\nCapture the boss area, then pick clear floor in the preview.\nFight = return position. Escape = warning destination.\nSaved automatically for future runs and app restarts.\nPicking does not tap the game. Test clearance for all five.',wraplength=460).pack(anchor='w',pady=10)
        names=editing.get('boss_names',[])
        choices=[f'{i+1}: {names[i] if i<len(names) else "Boss"}' for i in range(editing['bosses'])]
        previous=getattr(self,'position_selection',(None,'0',None))
        initial=min(int(previous[1]),len(choices)-1) if previous[0]==map_key(editing) else 0
        if boss_index is not None:initial=boss_index
        selected=tk.StringVar(value=choices[initial]);combo=ttk.Combobox(body,textvariable=selected,values=choices,state='readonly',width=35);combo.pack(anchor='w')
        enabled=tk.BooleanVar();status=tk.StringVar();stop_x=tk.StringVar();stop_y=tk.StringVar();stop_status=tk.StringVar()
        def row():return self.cfg.setdefault('boss_positions',{}).setdefault(map_key(editing),{}).setdefault(str(combo.current()),{})
        def refresh(*args):
            values=row();enabled.set(values.get('enabled',False))
            status.set('\n'.join(f'{k.title()}: {values.get(k,"not set")}' for k in ('fight','escape')))
            stops=self.cfg.get('mob_stops',{}).get(map_key(editing),{})
            point=stops.get(str(combo.current()))
            stop_x.set(str(point[0]) if point else '');stop_y.set(str(point[1]) if point else '')
            stop_status.set('Go straight to boss' if str(combo.current()) in stops and point is None else
                            'Saved mob stop' if point else 'Automatic approach stop')
        combo.bind('<<ComboboxSelected>>',refresh);ttk.Label(body,textvariable=status).pack(anchor='w',pady=8)
        def pick(kind):
            if self.picture is None:return self.error('Capture the game first.')
            self.position_selection=(map_key(editing),str(combo.current()),kind)
            self.mode='boss-position';self.selection=None;self.show_preview()
            self.accept_button.configure(text=f'Save {kind} position')
            self.instruction.set(f'{selected.get()}: click clear floor for the {kind} position, then Save. This saves map coordinates without tapping the game.')
            window.destroy()
        buttons=ttk.Frame(body);buttons.pack(fill='x')
        for kind in ('fight','escape'):
            ttk.Button(buttons,text=f'Pick {kind} position',command=lambda k=kind:pick(k)).pack(side='left',padx=4)
        def toggle():
            values=row()
            if enabled.get() and not all(values.get(k) for k in ('fight','escape')):
                enabled.set(False);return self.error('Save both positions before enabling them.')
            values['enabled']=enabled.get();save(self.cfg)
        ttk.Checkbutton(body,text='Use these positions for this boss',variable=enabled,command=toggle).pack(anchor='w',pady=10)
        def clear():
            row().clear();save(self.cfg);refresh()
        ttk.Button(body,text='Clear this boss’s positions',command=clear).pack(anchor='w')
        ttk.Label(body,text='Optional mob-clearing stop · minimap X, Y').pack(anchor='w',pady=(12,2))
        mob=ttk.Frame(body);mob.pack(anchor='w')
        ttk.Entry(mob,textvariable=stop_x,width=6).pack(side='left')
        ttk.Entry(mob,textvariable=stop_y,width=6).pack(side='left',padx=6)
        def mob_stop(action):
            stops=self.cfg.setdefault('mob_stops',{}).setdefault(map_key(editing),{})
            key=str(combo.current())
            if action=='save':
                try:
                    from legion.navigation import navigator_for_config
                    from legion.preclear import staging_point
                    x,y=int(stop_x.get()),int(stop_y.get())
                    nav=navigator_for_config(dict(editing,avoidance_mode='Preview'))
                    if staging_point(nav,[x,y]) is None:raise ValueError()
                except (ValueError,TypeError,AttributeError):return self.error('Choose valid walkable minimap coordinates in this dungeon.')
                stops[key]=[x,y]
            elif action=='skip':stops[key]=None
            else:stops.pop(key,None)
            save(self.cfg);refresh()
        for title,action in [('Save stop','save'),('Skip stop','skip'),('Automatic','auto')]:
            ttk.Button(mob,text=title,command=lambda a=action:mob_stop(a)).pack(side='left',padx=3)
        ttk.Label(body,textvariable=stop_status).pack(anchor='w')
        ttk.Button(body,text='Close',command=window.destroy).pack(anchor='e');refresh()

    def toggle_avoidance(self):
        if self.running: return
        self.cfg['avoidance_mode']='Dodge' if self.avoid_var.get() else 'Off'
        save(self.cfg)
        self.log('Avoid damage enabled for the next run.' if self.avoid_var.get() else 'Avoidance off: ignore warning areas.')

    def change_activity(self):
        if self.running:return
        self.dungeon_options.pack_forget();self.quest_options.pack_forget();self.fishing_options.pack_forget()
        {'Repeatable quests':self.quest_options,'Fishing':self.fishing_options}.get(self.activity_var.get(),self.dungeon_options).pack(fill='x')
        self.cfg['activity']=self.activity_var.get()
        save(self.cfg)

    def toggle_quest_teleport(self):
        if self.running:return
        self.cfg['quest_teleport']=self.quest_teleport_var.get()
        save(self.cfg)

    def save_mob_option(self):
        self.cfg['clear_mobs']=self.clear_mobs_var.get();save(self.cfg)

    def collect(self):
        activity=self.activity_var.get()
        timer_seconds(self.cfg)
        self.cfg.update(activity=activity,adb=self.adb_var.get(),serial=self.device_var.get())
        if activity=='Fishing':
            count,lead=self.fishing_runs_var.get(),self.fishing_lead_var.get()
            if not 0<=count<=9999 or not 0<=lead<=100:raise ValueError('Choose 0–9999 fishing attempts and 0–100 ms input lead.')
            self.cfg.update(fishing_runs=count,fishing_bait=self.fishing_bait_var.get(),fishing_lead_ms=lead)
            save(self.cfg);return
        if activity=='Repeatable quests':
            count,retry=self.quest_runs_var.get(),self.quest_retry_var.get()
            if not 0<=count<=9999 or not 30<=retry<=7200:
                raise ValueError('Choose 0–9999 quest repeats and a retry interval of 30–7200 seconds.')
            self.cfg.update(quest_runs=count,quest_retry=retry,quest_teleport=self.quest_teleport_var.get())
            save(self.cfg)
            return
        n, runs = self.boss_var.get(), self.runs_var.get()
        if not 1 <= n <= 40 or not 0 <= runs <= 9999: raise ValueError('Choose 1–40 bosses and 0–9999 dungeons.')
        limit = self.max_var.get()
        if not 10 <= limit <= 7200: raise ValueError('Visual timeout must be 10–7200 seconds.')
        self.cfg.update(adb=self.adb_var.get(), serial=self.device_var.get(), bosses=n, runs=runs,
                        mode=self.wait_mode.get(), max_wait=limit,clear_mobs=self.clear_mobs_var.get())
        while len(self.cfg['waits']) < n: self.cfg['waits'].append([90, 120])
        self.cfg['waits'] = self.cfg['waits'][:n]
        save(self.cfg)

    def teach_roster(self):
        if self.running or self.busy: return
        try: self.collect()
        except Exception as exc: return self.error(str(exc))
        if self.picture is None: return self.error('Capture the game first.')
        self.show_preview()
        self.mode, self.recorded, self.selection = 'roster', [], None
        self.accept_button.configure(text='Save boss portrait')
        self.roster_prompt()

    def roster_prompt(self):
        names=self.cfg.get('boss_names',[])
        name=names[len(self.recorded)] if len(self.recorded)<len(names) else ''
        self.instruction.set(f'Teach boss {len(self.recorded)+1} of {self.cfg["bosses"]}: {name}. Drag a tight rectangle around its portrait (a visible distinctive portion is okay), then Save. Use Scroll up/down to reach hidden rows. This does not start an encounter.')

    def teach_restart(self):
        if self.running or self.busy: return
        if self.picture is None: return self.error('Capture the game first.')
        self.show_preview()
        self.mode, self.recorded, self.selection = 'restart', [], None
        self.control = Control()
        self.accept_button.configure(text='Save step and tap')
        self.restart_prompt()

    def restart_prompt(self):
        self.instruction.set(f'Restart step {len(self.recorded)+1}/{len(STEPS)}: {STEPS[len(self.recorded)]}. Start with a completed dungeon. Click the CENTER of that button in this preview, then “Save step and tap”. This sends a real tap. Wait for the next dialog before saving its step.')

    def accept(self):
        if self.running or self.busy or not self.mode or not self.selection: return
        if self.mode=='boss-position':
            from legion.navigation import navigator_for_config
            from legion.positions import record_point
            try:
                cfg=copy.deepcopy(self.cfg);cfg['avoidance_mode']='Dodge';cfg['catalog_id']=self.position_selection[0]
                nav=navigator_for_config(cfg)
                if nav is None:raise ValueError('Select a supported mapped dungeon before saving map positions.')
                point=record_point(self.picture,self.tap_point,self.cfg['panel'],nav.locate(self.picture,self.cfg['panel']))
            except Exception as exc:return self.error(str(exc))
            family,index,kind=self.position_selection
            row=self.cfg.setdefault('boss_positions',{}).setdefault(family,{}).setdefault(index,{})
            row[kind]=point;row['enabled']=all(row.get(k) for k in ('fight','escape'))
            save(self.cfg);self.cancel();self.log(f'Boss {int(index)+1} {kind} position saved. '+('Both positions enabled.' if row['enabled'] else 'Save the other position to enable.'))
            self.position_settings(getattr(self,'position_edit_dungeon',None),int(index));return
        if self.mode=='anchor':
            x,y=self.tap_point
            self.cfg['avoidance_anchor']=[x/self.picture.width,y/self.picture.height]
            save(self.cfg); self.cancel()
            self.log('Character position saved for avoidance; no game click sent.')
            return
        box = tuple(round(v) for v in self.selection)
        if box[2]-box[0] < 8 or box[3]-box[1] < 8: return self.error('Select a region at least 8 by 8 pixels.')
        crop = self.picture.crop(box)
        if self.mode == 'panel':
            self.cfg['panel'] = [v/(self.picture.width if i%2 == 0 else self.picture.height) for i,v in enumerate(box)]
            self.cfg['screen_ratio'] = self.picture.height/self.picture.width
            self.cfg['calibrated'] = True
            self.cancel()
        elif self.mode in ('go', 'skull'):
            crop.save(data_dir()/f'{self.mode}.png')
            self.cancel()
        elif self.mode == 'roster':
            center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
            markers = []
            for kind in ('go', 'skull'):
                markers.extend(matches(self.picture, Image.open(template_path(kind)), self.cfg['panel'], self.cfg['threshold']))
            candidates = [h for h in markers if h.x > center[0]+30 and abs(h.y-center[1]) < 36]
            if not candidates: return self.error('No Go/skull found alongside that portrait. Check the marker crops and use Check setup.')
            hit = min(candidates, key=lambda h: abs(h.y-center[1]))
            # Reject repeated crops before saving an ambiguous boss order.
            for row in self.recorded:
                old = Image.open(resolve_template(row['template']))
                if matches(self.picture, old, (box[0]/self.picture.width, max(0,(box[1]-5)/self.picture.height),
                                              box[2]/self.picture.width, min(1,(box[3]+5)/self.picture.height)), .9, scales=(1,)):
                    return self.error('This looks like a boss already taught. Select the next boss in order.')
            filename = f'portrait-{uuid.uuid4().hex}.png'
            crop.save(data_dir()/filename)
            names=self.cfg.get('boss_names',[])
            name=names[len(self.recorded)] if len(self.recorded)<len(names) else f'Boss {len(self.recorded)+1}'
            self.recorded.append({'template': filename, 'status_dy': hit.y-center[1], 'name':name})
            self.selection = None
            if len(self.recorded) == self.cfg['bosses']:
                self.cfg['roster'] = self.recorded
                if not self.cfg.get('catalog_id'): self.cfg['profile']='Custom dungeon'
                self.cfg.pop('dungeon_template',None)
                self.cfg.pop('panel_header_template',None)
                self.cfg['screen_ratio'] = self.picture.height/self.picture.width
                self.cfg['calibrated'] = True
                self.cancel(); self.log('Boss order saved. Each row will be verified before a tap.')
            else: self.roster_prompt()
        elif self.mode == 'restart':
            try: adb = self.get_adb()
            except Exception as exc: return self.error(str(exc))
            index = len(self.recorded)
            filename = f'restart-{uuid.uuid4().hex}.png'
            crop.save(data_dir()/filename)
            x, y = self.tap_point
            native_factor = None
            step = {'name': STEPS[index], 'template': filename, 'point': [x/self.picture.width, y/self.picture.height],
                    'offset': [x-(box[0]+box[2])/2, y-(box[1]+box[3])/2], 'delay': self.cfg['step_delay'],
                    'optional':index in (5,6,8),'auto_wait':index==5}
            expected = self.picture.copy()
            def work():
                self.control.check()
                fresh_native = adb.screenshot()
                fresh = normalized(fresh_native)
                if fresh.size != expected.size: raise ValueError('Resolution changed. Capture and select again.')
                region = [max(0,step['point'][0]-.15), max(0,step['point'][1]-.06), min(1,step['point'][0]+.15), min(1,step['point'][1]+.06)]
                hits = matches(fresh, crop, region, self.cfg['threshold'], scales=(1,))
                if not hits: raise ValueError('That button changed since capture. Capture again before teaching it.')
                hit = max(hits, key=lambda h:h.score)
                self.control.check()
                factor = fresh_native.width/780
                adb.tap((hit.x+step['offset'][0])*factor, (hit.y+step['offset'][1])*factor)
                self.control.wait(step['delay'])
                return normalized(adb.screenshot())
            def done(im):
                self.recorded.append(step); self.set_picture(im)
                if len(self.recorded) == len(STEPS):
                    self.cfg['restart'] = self.recorded
                    save(self.cfg); self.cancel(); self.log('All restart steps saved.')
                else: self.restart_prompt()
            self.async_job(work, done)
            return
        save(self.cfg); self.render()

    def cancel(self):
        if self.busy: return
        self.mode, self.selection = None, None
        self.accept_button.configure(text='Save selection')
        self.instruction.set('Preview only. Capture refreshes the screen. Boss selection follows skulls; shared restart steps are included.')
        self.render()

    def manual_scroll(self, down):
        if self.running or self.busy: return
        try: adb = self.get_adb()
        except Exception as exc: return self.error(str(exc))
        if self.picture is None: return
        self.control = Control()
        cfg = copy.deepcopy(self.cfg)
        def work():
            runner = Runner(adb, cfg, self.control)
            runner.screen(); runner.scroll(down)
            return runner.screen()
        self.async_job(work, self.set_picture)

    def edit_waits(self):
        if self.running or self.busy: return
        try: self.collect()
        except Exception as exc: return self.error(str(exc))
        window = tk.Toplevel(self); window.title('Random per-boss waits'); window.geometry('420x580')
        ttk.Label(window, text='Seconds after clicking Go to start each encounter.\nA fresh value is chosen between min and max.', padding=12).pack()
        canvas = tk.Canvas(window, bg='#141b26', highlightthickness=0)
        scroll = ttk.Scrollbar(window, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y'); canvas.pack(fill='both', expand=True)
        frame = ttk.Frame(canvas); canvas.create_window((0,0), window=frame, anchor='nw')
        values = []
        for i, pair in enumerate(self.cfg['waits']):
            names=self.cfg.get('boss_names',[])
            name=names[i] if i<len(names) else f'Boss {i+1}'
            ttk.Label(frame, text=f'{i+1}. {name}', padding=8).grid(row=i,column=0)
            fields = [tk.StringVar(value=str(v)) for v in pair]
            values.append(fields)
            for j, v in enumerate(fields): ttk.Entry(frame, textvariable=v, width=10).grid(row=i,column=j+1,padx=5)
        frame.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        def finish():
            try:
                waits = [[float(v.get()) for v in pair] for pair in values]
                if any(not 1 <= a <= b <= 7200 for a,b in waits): raise ValueError('Each row needs 1 ≤ minimum ≤ maximum ≤ 7200 seconds.')
                self.cfg['waits'] = waits; save(self.cfg); window.destroy()
            except Exception as exc: messagebox.showerror('Waits', str(exc), parent=window)
        ttk.Button(window, text='Save minimum / maximum', command=finish).pack(pady=10)

    def settings(self):
        if self.running or self.busy: return
        window = tk.Toplevel(self); window.title('Settings')
        fields = [('threshold','Go/skull and restart confidence', .65,.99), ('portrait_threshold','Portrait confidence', .7,.99),
                  ('scroll_limit','Swipes per search pass (4 passes)', 2,60), ('step_delay','Wait after each restart tap',1,30), ('load_wait','Dungeon loading wait',2,120)]
        variables = {}
        for i,(key,label,low,high) in enumerate(fields):
            ttk.Label(window,text=label,padding=8).grid(row=i,column=0,sticky='w')
            v=tk.StringVar(value=str(self.cfg[key])); variables[key]=v
            ttk.Entry(window,textvariable=v,width=10).grid(row=i,column=1,padx=10)
        ticket_loot=tk.BooleanVar(value=self.cfg.get('solo_loot_tickets',False))
        ttk.Checkbutton(window,text='Use DG tickets for solo boss loot (1 per chest)',
                        variable=ticket_loot).grid(row=len(fields),column=0,columnspan=2,padx=8,pady=8,sticky='w')
        def finish():
            try:
                for key,label,low,high in fields:
                    value=float(variables[key].get())
                    if not low <= value <= high: raise ValueError(f'{label}: use {low}–{high}.')
                    self.cfg[key]=int(value) if key=='scroll_limit' else value
                self.cfg['solo_loot_tickets']=ticket_loot.get()
                save(self.cfg); window.destroy()
            except Exception as exc: messagebox.showerror('Settings',str(exc),parent=window)
        ttk.Button(window,text='Save',command=finish).grid(row=len(fields)+1,column=0,columnspan=2,pady=10)

    def load_preset(self):
        if self.running or self.busy: return
        apply_catalog_roster(self.cfg,{'id':'S_f1002','name':'Snakebog (Hero)'})
        self.boss_var.set(self.cfg['bosses']); self.wait_mode.set(self.cfg['mode'])
        save(self.cfg); self.render()
        self.log('Loaded Snakebog (Hero): 8 ordered bosses and the recorded restart sequence.')

    def catalog(self):
        if self.running or self.busy: return
        data=json.loads((assets()/'dungeons.json').read_text(encoding='utf8'))
        window=tk.Toplevel(self); window.title('Dungeon boss catalog'); window.geometry('660x760')
        ttk.Label(window,text='Game configuration snapshot · '+data['version']+' · '+data['retrieved'],padding=10).pack(anchor='w')
        search=tk.StringVar()
        ttk.Entry(window,textvariable=search).pack(fill='x',padx=10)
        listing=tk.Listbox(window,bg='#1c2634',fg='white',height=10,exportselection=False)
        listing.pack(fill='x',padx=10,pady=8)
        bosses=tk.Listbox(window,bg='#1c2634',fg='white',height=8,exportselection=False)
        bosses.pack(fill='x',padx=10,pady=4)
        details=tk.Text(window,bg='#0d131d',fg='#dbe8f7',height=6,wrap='word',font=('Segoe UI',11))
        details.pack(fill='both',expand=True,padx=10)
        shown=[]
        def boss_details(event=None):
            if not listing.curselection() or not bosses.curselection():return
            from legion.warning_catalog import candidates
            d=shown[listing.curselection()[0]];b=d['bosses'][bosses.curselection()[0]]
            skills=candidates(d,b)
            details.delete('1.0','end')
            details.insert('end',b['name']+'\n\n')
            if skills:
                details.insert('end','Configuration candidates:\n'+'\n'.join(f'• {s["shape"]}, {s["cast_ms"]/1000:g}s cast — {s["id"]}' for s in skills)+'\n\nMatched by internal boss number; assignment and on-screen detection are not live-verified.\n')
            else:details.insert('end','No warning-to-boss mapping resolved from the available configuration. This does not mean the boss has no warning.\n')
            details.insert('end','\nDefault escape: recorded Go route, about three seconds or farther back. Optional positions require a supported, verified map (RageAbyss, Snakebog, Dim Mine, Moonclaw and Labregan Normal / Hero).')
        def filter_rows(*args):
            shown[:]=[d for d in data['dungeons'] if search.get().lower() in (d['name']+' '+d['id']).lower()]
            listing.delete(0,'end')
            bosses.delete(0,'end');details.delete('1.0','end')
            for d in shown:
                ready=' — skull order' if d['bosses'] else ' — set count manually'
                listing.insert('end',f'{d["name"]}  ({len(d["bosses"])} bosses)  [{d["id"]}]{ready}')
        def selected(event=None):
            if not listing.curselection(): return
            d=shown[listing.curselection()[0]]
            details.delete('1.0','end')
            bosses.delete(0,'end')
            for i,b in enumerate(d['bosses']):bosses.insert('end',f'{i+1}. {b["name"]}')
            if d['bosses']:bosses.selection_set(0)
            details.insert('end','\n\nUses the boss count and selects the row directly below the preceding skull. Shared reward/restart menus are included. No portraits to teach. Other maps have not been individually play-tested.')
            if not d['complete']: details.insert('end','\n\nSome entries have IDs only in this data snapshot.')
            boss_details()
        def use():
            if not listing.curselection(): return
            d=shown[listing.curselection()[0]]
            ready=apply_catalog_roster(self.cfg,d)
            self.boss_var.set(self.cfg['bosses']); save(self.cfg); window.destroy()
            self.log(f'{d["name"]}: {self.cfg["bosses"]} bosses; follow skulls with shared restart menus.')
        search.trace_add('write',filter_rows); listing.bind('<<ListboxSelect>>',selected); filter_rows()
        bosses.bind('<<ListboxSelect>>',boss_details)
        def positions():
            if not listing.curselection() or not bosses.curselection():return
            dungeon=shown[listing.curselection()[0]];index=bosses.curselection()[0]
            window.destroy();self.position_settings(dungeon,index)
        ttk.Button(window,text='Selected boss: optional fight / escape positions',command=positions).pack(pady=6)
        ttk.Button(window,text='Use this roster',command=use).pack(pady=10)

    def check_setup(self):
        if self.running or self.busy or self.picture is None: return
        self.show_preview()
        counts = {name:len(matches(self.picture,Image.open(template_path(name)),self.cfg['panel'],self.cfg['threshold'])) for name in ('go','skull')}
        self.log(f'Preview recognition: {counts["go"]} Go, {counts["skull"]} skull(s).')
        if self.cfg['roster']:
            runner=Runner(self.get_adb(),self.cfg,Control())
            seen=runner.visible(self.picture)
            self.log('Recognized portraits: '+(', '.join(f'{i+1}. {self.cfg["roster"][i].get("name","Boss")}' for i in seen) or 'none'))
        self.render()
        for name,color in [('go','#70ef90'),('skull','#ffacaa')]:
            for h in matches(self.picture,Image.open(template_path(name)),self.cfg['panel'],self.cfg['threshold']):
                self.canvas.create_rectangle(*[v*self.display_scale for v in (h.x-h.width/2,h.y-h.height/2,h.x+h.width/2,h.y+h.height/2)],outline=color,width=2)

    def start(self):
        if self.running or self.busy: return
        try:
            self.collect()
            if self.cfg['activity']=='Dungeons' and self.cfg.get('selection_mode')!='skull_order' and len(self.cfg['roster']) != self.cfg['bosses']:
                raise ValueError(f'{self.cfg.get("profile","This dungeon")}: {len(self.cfg["roster"])} of {self.cfg["bosses"]} portraits saved. Teach the missing boss portraits before starting.')
            if self.cfg['activity']=='Dungeons' and self.cfg['runs'] != 1 and len(self.cfg['restart']) != len(STEPS): raise ValueError('Teach all restart steps before repeating dungeons.')
            adb = self.get_adb()
            run_session=Session(self.cfg,self.history)
        except Exception as exc: return self.error(str(exc))
        self.cancel(); self.control=Control(); self.running=True
        self.session=run_session;self.control.session=run_session
        if self.preview_visible.get():self.control.preview.set()
        self.start_button.configure(state='disabled'); self.status.set('Running. F8 pauses; F9 stops.')
        self.avoid_check.configure(state='disabled')
        self.activity_box.configure(state='disabled')
        self.quest_teleport_check.configure(state='disabled')
        cfg=copy.deepcopy(self.cfg)
        def emit(kind,value):
            run_session.handle(kind,value)
            if kind not in ('quest_identity','quest_count','quest_rewards','fishing_count'):self.events.put((kind,value))
        def work():
            runner=None;result='Requested run finished.'
            try:
                if cfg['activity']=='Repeatable quests':
                    from legion.quests import QuestRunner
                    runner_type=QuestRunner
                elif cfg['activity']=='Fishing':
                    from legion.fishing import FishingRunner
                    runner_type=FishingRunner
                else:runner_type=Runner
                runner=runner_type(adb,cfg,self.control,emit)
                self.control.wait(3)
                runner.run()
            except Stopped as exc:result=str(exc) or 'Stopped. No further taps will be sent.'
            except Exception as exc:
                if runner and runner.last_image: runner.last_image.save(data_dir()/'last-issue.png')
                result=str(exc)
            finally:
                run_session.finish(result)
                self.events.put(('finished',result))
        threading.Thread(target=work,daemon=True).start()

    def pause(self):
        if not self.running: return
        if self.control.paused.is_set():
            self.control.paused.clear(); self.pause_button.configure(text='Pause · F8'); self.status.set('Running.')
        else:
            self.control.paused.set(); self.pause_button.configure(text='Resume · F8'); self.status.set('Paused. A tap already sent may finish. F8 resumes.')
        if self.session:self.session.pause(self.control.paused.is_set())

    def stop(self):
        self.control.stop.set(); self.control.paused.clear()
        self.status.set('Stop requested. Waiting for any active Android command to return.')

    def error(self, text):
        self.status.set(text); self.log(text,important=True)

    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='done':
                    self.busy=False
                    callback,result=value
                    if callback: callback(result)
                elif kind=='error': self.busy=False; self.error(value)
                elif kind=='image': self.set_picture(value)
                elif kind=='stage': self.status.set(value)
                elif kind=='log':
                    if self.log(value):self.status.set(value)
                elif kind=='count': self.log(f'Completed dungeons: {value}')
                elif kind=='attention':
                    self.pause_button.configure(text='Resume · F8'); self.status.set(value); self.log(value,important=True)
                elif kind=='finished':
                    self.running=False; self.start_button.configure(state='normal'); self.pause_button.configure(text='Pause · F8')
                    self.avoid_check.configure(state='normal')
                    self.activity_box.configure(state='readonly')
                    self.quest_teleport_check.configure(state='normal')
                    self.status.set(value); self.log(value,important=True)
        except queue.Empty: pass
        except Exception as exc: self.error(str(exc))
        if time.monotonic()-self.last_dashboard_update>=1:
            self.last_dashboard_update=time.monotonic()
            if self.session:
                s=self.session.snapshot()
                from legion.dashboard import rep_text
                rewards=''
                if s['activity']=='Repeatable quests':
                    rewards=' · '+' · '.join(f'{title}: {rep_text(s[key],s[key+"_known"],s["completed"])}' for key,title in [('rep','Rep'),('bound_gold','Gold'),('blue_crystals','Crystals')])
                self.quick_stats.set(f'{s["completed"]} completed · {duration(s["elapsed"])}{rewards}')
            else:self.quick_stats.set(f'No run started · Timer: {self.cfg.get("stop_mode","Off")} · Dashboard for details')
        if self.hotkeys:
            msg=wintypes.MSG()
            while ctypes.windll.user32.PeekMessageW(ctypes.byref(msg),None,0x312,0x312,1):
                if msg.wParam==801: self.pause()
                elif msg.wParam==802: self.stop()
        self.after(100,self.poll)

    def _hotkeys(self):
        if sys.platform=='win32':
            for ident,key in [(801,0x77),(802,0x78)]:
                if ctypes.windll.user32.RegisterHotKey(None,ident,0x4000,key): self.hotkeys.append(ident)
            if len(self.hotkeys)!=2: self.log('Some global hotkeys are unavailable. Use the visible Pause / Stop buttons.')

    def guide(self):
        base=Path(getattr(sys,'_MEIPASS',Path(__file__).parent))
        os.startfile(str(base/'GUIDE.html'))

    def close(self):
        self.control.stop.set(); self.control.paused.clear()
        if '--smoke-test' not in sys.argv:
            try: self.collect()
            except (ValueError, tk.TclError, OSError): pass
        for ident in self.hotkeys: ctypes.windll.user32.UnregisterHotKey(None,ident)
        self.destroy()


if __name__=='__main__':
    instance_mutex=None
    if sys.platform=='win32' and '--self-test' not in sys.argv and '--smoke-test' not in sys.argv:
        kernel=ctypes.windll.kernel32
        kernel.CreateMutexW.restype=wintypes.HANDLE
        kernel.CreateMutexW.argtypes=[ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR]
        instance_mutex=kernel.CreateMutexW(None,False,'Local\\MiniLegionRunner')
        if kernel.GetLastError()==183:
            messagebox.showinfo('Mini Legion Runner','Mini Legion Runner is already open. Use its existing window.')
            sys.exit(0)
    if '--self-test' in sys.argv:
        import tempfile
        import av
        av.CodecContext.create('h264','r')
        from legion.capture import server_file
        server_file()
        from legion.config import assets
        from legion.navigation import MapNavigator
        from legion.navigation import MAP_REFERENCES
        for name in MAP_REFERENCES.values():MapNavigator(assets()/'navigation'/f'{name}.npz')
        from legion.leader import coordinate_templates
        from legion.preclear import landmarks
        coordinate_templates();assert len(landmarks())==3
        from legion.combat_panel import template
        for name in ('expand','collapse','leave','boss-frame','boss-percent','boss-bar-end','friendly-pet-paw','black-leopard-name'): template(name).load()
        from legion.quests import template as quest_template
        for name in ('world','repeat','repeat-video','repeat-details','teleport','teleport-orb','teleport-prefix','complete','accept','gratz','confirm'): quest_template(name).load()
        from legion.fishing import template as fishing_template
        for name in ('fish','pull','start','free','drop','raid-off'):fishing_template(name)
        for name in ('go','skull'): Image.open(assets()/f'{name}.png').load()
        from legion.solo_loot import template as solo_loot_template
        for name in ('title','free','open','world-side','world-lock','world-lid','item-type','tap-close','reward-behind-item','dg-ticket','ticket-cost-one'):solo_loot_template(name).load()
        from legion.dungeon_mode import _label as dungeon_label
        for mode in ('normal','hero'):dungeon_label(mode).load()
        from legion.positions import boss_positions
        for index in (0,4):assert boss_positions({'catalog_id':'S_f1004'},index)['escape_only']
        from legion.health import glyphs
        glyphs()
        # Exercise the compiled warning expressions in packaged builds too.
        import numpy as np
        from legion.avoidance import warm_floor_warning
        normal=np.full((8,8,3),(233,161,31),np.float32)
        assert not warm_floor_warning(normal,normal).any()
        from legion.rewards import digits,icon,KEYS
        assert set(digits()[0])==set('0123456789')
        for key in KEYS:icon(key).load()
        from legion.session import Session,History
        from legion.dashboard import Dashboard
        with tempfile.TemporaryDirectory() as directory:
            session=Session({'activity':'Repeatable quests'},History(Path(directory)/'history.json'))
            session.finish('Self-test')
        print('Mini Legion Runner assets and imports OK')
    else:
        try:
            app=App()
            if '--smoke-test' in sys.argv: app.after(1500,app.close)
            app.mainloop()
        except Exception as exc:
            import traceback
            (data_dir()/'startup-error.log').write_text(traceback.format_exc(),encoding='utf-8')
            messagebox.showerror('Mini Legion Runner',f'{exc}\nDetails: {data_dir()/"startup-error.log"}')
