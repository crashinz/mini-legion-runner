"""Compact dashboard window, timer settings, and local quest history."""
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image,ImageTk

from .config import save
from .session import duration,timer_seconds,decode_title


def rep_text(rep,known,total):
    if not total:return '0'
    if not known:return 'Unknown'
    return f'{rep:,}'+(' (partial)' if known<total else '')


class Dashboard(tk.Toplevel):
    def __init__(self,app):
        super().__init__(app);self.app=app;self.title('Run dashboard');self.geometry('780x700');self.minsize(700,650)
        self.configure(bg='#141b26');self.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh_job=None;self.sort_key='per_hour';self.reverse=True
        tabs=ttk.Notebook(self);tabs.pack(fill='both',expand=True,padx=12,pady=12)
        current=ttk.Frame(tabs,padding=14);quests=ttk.Frame(tabs,padding=14);recent=ttk.Frame(tabs,padding=14)
        tabs.add(current,text='Current run');tabs.add(quests,text='Quest efficiency');tabs.add(recent,text='Recent runs')
        self.summary=tk.StringVar(value='Start a run to see its progress.')
        ttk.Label(current,textvariable=self.summary,wraplength=680,justify='left',font=('Segoe UI',11)).pack(fill='x')
        self.stage=tk.StringVar();ttk.Label(current,textvariable=self.stage,wraplength=680,foreground='#8cc7ff').pack(fill='x',pady=12)
        timer=ttk.LabelFrame(current,text='Timed stopping — next run',padding=12);timer.pack(fill='x',pady=8)
        self.mode=tk.StringVar(value=app.cfg.get('stop_mode','Off'))
        self.minutes=tk.StringVar(value=str(app.cfg.get('stop_minutes',60)))
        self.clock=tk.StringVar(value=app.cfg.get('stop_clock','23:00'))
        self.behavior=tk.StringVar(value=app.cfg.get('stop_behavior','Finish current'))
        line=ttk.Frame(timer);line.pack(fill='x')
        ttk.Combobox(line,textvariable=self.mode,values=['Off','After minutes','At clock time'],state='readonly',width=19).pack(side='left')
        ttk.Label(line,text='Minutes').pack(side='left',padx=(10,4));ttk.Entry(line,textvariable=self.minutes,width=7).pack(side='left')
        ttk.Label(line,text='Time (24h)').pack(side='left',padx=(10,4));ttk.Entry(line,textvariable=self.clock,width=7).pack(side='left')
        line=ttk.Frame(timer);line.pack(fill='x',pady=10)
        ttk.Combobox(line,textvariable=self.behavior,values=['Finish current','Stop immediately'],state='readonly',width=22).pack(side='left')
        ttk.Button(line,text='Save timer',command=self.save_timer).pack(side='left',padx=10)
        ttk.Label(timer,text='Clock times use your computer’s local time; a passed time means tomorrow.\nThe timer includes pauses. Finish current claims rewards before stopping and can run past the deadline.\nImmediate stop prevents further input; a command already sent may finish.',wraplength=650,foreground='#9eafc6').pack(fill='x')
        self.note=tk.StringVar();ttk.Label(current,textvariable=self.note,wraplength=680).pack(fill='x',pady=8)
        ttk.Label(current,text='Average cycle and repeats/hour use full loops between verified completions, excluding pauses. The first turn-in is counted but not timed as a full loop. Rewards are read from each turn-in screen. Unreadable amounts remain unknown; loot, spending and account balances are not included.',wraplength=680,foreground='#9eafc6').pack(fill='x',pady=8)
        self.quest_tree=self.tree(quests,('label','completed','average','per_hour','rep','bound_gold','blue_crystals','rep_hour'),
            ('Quest','Turn-ins','Avg cycle','Repeats/h','Rep earned','Bound gold','Blue crystals','Rep/h'),(125,60,75,75,80,85,90,65),height=10)
        for key in ('completed','average','per_hour','rep','bound_gold','blue_crystals','rep_hour'):
            self.quest_tree.heading(key,command=lambda k=key:self.sort(k))
        self.quest_tree.bind('<<TreeviewSelect>>',self.select_quest)
        self.title_preview=ttk.Label(quests,text='Select a quest to see its captured title.');self.title_preview.pack(pady=8,anchor='w')
        line=ttk.Frame(quests);line.pack(fill='x',pady=5)
        self.quest_name=tk.StringVar();self.quest_rep=tk.StringVar();self.quest_gold=tk.StringVar();self.quest_crystals=tk.StringVar()
        ttk.Label(line,text='Name').pack(side='left');ttk.Entry(line,textvariable=self.quest_name,width=32).pack(side='left',padx=6)
        ttk.Button(line,text='Save quest',command=self.save_quest).pack(side='left')
        line=ttk.Frame(quests);line.pack(fill='x',pady=5)
        for title,var in [('Last rep / turn-in',self.quest_rep),('Bound gold',self.quest_gold),('Blue crystals',self.quest_crystals)]:
            ttk.Label(line,text=title).pack(side='left');ttk.Entry(line,textvariable=var,width=7,state='readonly').pack(side='left',padx=(5,12))
        self.quest_note=tk.StringVar(value='Rewards are read automatically on each turn-in; these fields show the last known amounts.\nUnreadable rewards stay unknown rather than reusing an earlier amount.\nTotals include confirmed quest rewards only, not loot, spending or account balances.')
        ttk.Label(quests,textvariable=self.quest_note,wraplength=680,foreground='#9eafc6').pack(fill='x',pady=12)
        self.recent_tree=self.tree(recent,('date','activity','count','elapsed','rep','bound_gold','blue_crystals','reason'),
            ('Started','Activity','Done','Elapsed','Rep','Bound gold','Blue crystals','Result'),(140,130,45,80,65,90,90,250),height=18)
        ttk.Label(recent,text='The last 100 run summaries are stored locally. Quest totals remain across app restarts.\nA force-close can leave the last run summary missing; turn-ins are saved when confirmed.',wraplength=680,foreground='#9eafc6').pack(fill='x',pady=12)
        self.refresh()

    def tree(self,parent,columns,headings,widths,height):
        box=ttk.Frame(parent);box.pack(fill='both',expand=True)
        tree=ttk.Treeview(box,columns=columns,show='headings',height=height,selectmode='browse')
        for col,label,width in zip(columns,headings,widths):
            tree.heading(col,text=label);tree.column(col,width=width,minwidth=45,stretch=col in ('label','reason'))
        vertical=ttk.Scrollbar(box,orient='vertical',command=tree.yview);vertical.pack(side='right',fill='y')
        horizontal=ttk.Scrollbar(box,orient='horizontal',command=tree.xview);horizontal.pack(side='bottom',fill='x')
        tree.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set);tree.pack(fill='both',expand=True)
        return tree

    def save_timer(self):
        try:
            candidate=dict(self.app.cfg,stop_mode=self.mode.get(),stop_minutes=self.minutes.get(),stop_clock=self.clock.get(),stop_behavior=self.behavior.get())
            seconds=timer_seconds(candidate)
            if candidate['stop_mode']=='After minutes':candidate['stop_minutes']=float(self.minutes.get())
            self.app.cfg.update({k:candidate[k] for k in ('stop_mode','stop_minutes','stop_clock','stop_behavior')});save(self.app.cfg)
            self.note.set('Saved for the next run. '+('Timer off.' if seconds is None else f'If started now: {duration(seconds)} until the limit.'))
        except (ValueError,OSError) as exc:self.note.set(str(exc))

    def sort(self,key):
        self.reverse=not self.reverse if self.sort_key==key else True;self.sort_key=key;self.refresh_rows()

    def refresh_rows(self):
        rows=self.app.history.rows()
        for q in rows:
            q['average']=q['cycle_seconds']/q['cycles'] if q['cycles'] else None
            q['per_hour']=3600/q['average'] if q['average'] else None
            q['rep_hour']=3600*q['cycle_rep']/q['cycle_seconds'] if q['cycles'] and q['cycles']==q['cycle_rep_known'] else None
        rows.sort(key=lambda q:(q[self.sort_key] is not None,q[self.sort_key] or 0),reverse=self.reverse)
        for index,q in enumerate(rows):
            values=(q['label'],q['completed'],duration(q['average']) if q['average'] else '—',
                f'{q["per_hour"]:.1f}' if q['per_hour'] else '—',rep_text(q['rep'],q['rep_known'],q['completed']),
                rep_text(q['bound_gold'],q['bound_gold_known'],q['completed']),rep_text(q['blue_crystals'],q['blue_crystals_known'],q['completed']),
                f'{q["rep_hour"]:.0f}' if q['rep_hour'] is not None else '—')
            if self.quest_tree.exists(q['id']):self.quest_tree.item(q['id'],values=values);self.quest_tree.move(q['id'],'',index)
            else:self.quest_tree.insert('',index,iid=q['id'],values=values)
            if q['id'] in self.quest_tree.selection():
                for key,var in [('rep',self.quest_rep),('bound_gold',self.quest_gold),('blue_crystals',self.quest_crystals)]:
                    var.set('' if q[key+'_per_turn'] is None else str(q[key+'_per_turn']))
        with self.app.history.lock:sessions=list(reversed(self.app.history.data['sessions']))
        for index,s in enumerate(sessions):
            rewards=[rep_text(s.get(k,0),s.get(k+'_known',0),s['completed']) if s['activity']=='Repeatable quests' else '—' for k in ('rep','bound_gold','blue_crystals')]
            key=str(index);values=(s['started'][:19].replace('T',' '),s['label'],s['completed'],duration(s['elapsed']),*rewards,s['reason'])
            if self.recent_tree.exists(key):self.recent_tree.item(key,values=values)
            else:self.recent_tree.insert('','end',iid=key,values=values)

    def select_quest(self,event=None):
        selected=self.quest_tree.selection()
        if not selected:return
        with self.app.history.lock:q=dict(self.app.history.quest(selected[0]))
        self.quest_name.set(q['label']);self.quest_rep.set('' if q['rep_per_turn'] is None else str(q['rep_per_turn']))
        self.quest_gold.set('' if q['bound_gold_per_turn'] is None else str(q['bound_gold_per_turn']))
        self.quest_crystals.set('' if q['blue_crystals_per_turn'] is None else str(q['blue_crystals_per_turn']))
        mask=decode_title(q['title']);rgb=np.full((*mask.shape,3),(20,27,38),dtype=np.uint8);rgb[mask>50]=(74,180,255)
        image=Image.fromarray(rgb);image.thumbnail((600,50));image=image.resize((image.width*2,image.height*2)) if image.height<25 else image
        self.title_photo=ImageTk.PhotoImage(image);self.title_preview.configure(image=self.title_photo,text='')

    def save_quest(self):
        selected=self.quest_tree.selection()
        if not selected:return
        if self.app.running:
            self.quest_note.set('Stop the run before renaming its saved quest.');return
        try:
            with self.app.history.lock:rep=self.app.history.quest(selected[0])['rep_per_turn']
            self.app.history.edit(selected[0],self.quest_name.get(),rep)
            self.quest_note.set('Quest name saved. Reward amounts are read automatically.');self.refresh_rows()
        except ValueError as exc:self.quest_note.set(str(exc))

    def refresh(self):
        session=self.app.session
        if session:
            s=session.snapshot();average=duration(s['average']) if s['average'] else 'Waiting for a full cycle'
            rate=f'{s["per_hour"]:.1f}/hour' if s['per_hour'] else '—'
            reward_lines=[]
            if s['activity']=='Repeatable quests':
                for key,title in [('rep','Reputation'),('bound_gold','Bound gold'),('blue_crystals','Blue crystals')]:
                    value=rep_text(s[key],s[key+'_known'],s['completed'])
                    speed=f' · {s[key+"_hour"]:.0f}/hour' if s[key+'_hour'] is not None else ''
                    reward_lines.append(f'{title} from turn-ins: {value}{speed}')
            rewards='\n'.join(reward_lines)
            self.summary.set(f'{s["activity"]} · {s["label"]}\nCompleted: {s["completed"]}    Elapsed: {duration(s["elapsed"])}    Active: {duration(s["active"])}\nAverage cycle: {average}    Rate: {rate}\n{rewards}\nTimer: {s["timer"]}'+(f' · {s["stop_at"]:%a %H:%M}' if s['stop_at'] else ''))
            self.stage.set(s['stage'])
        if self.app.history.error:self.note.set(self.app.history.error)
        self.refresh_rows();self.refresh_job=self.after(1000,self.refresh)

    def close(self):
        if self.refresh_job:self.after_cancel(self.refresh_job)
        self.destroy();self.app.dashboard_window=None
