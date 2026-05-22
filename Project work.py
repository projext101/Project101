# -*- coding: utf-8 -*-
"""
Created on Mon May 18 00:15:54 2026

@author: Charles Benson
"""

import tkinter as tk
import numpy as np
from tkinter import ttk, messagebox


class Joint:
    def __init__(self, ID, x, y):
        self.ID = ID
        self.x_coordinate = float(x)
        self.y_coordinate = float(y)


class Member:
    def __init__(self, ID, startJoint, endJoint, E=200e9, A=0.001):
        self.ID = ID
        self.SJ = startJoint
        self.EJ = endJoint
        self.E = float(E)
        self.A = float(A)
        self.force = 0.0

    def length(self):
        dx = self.EJ.x_coordinate - self.SJ.x_coordinate
        dy = self.EJ.y_coordinate - self.SJ.y_coordinate
        return np.sqrt(dx**2 + dy**2)

    def angle(self):
        dx = self.EJ.x_coordinate - self.SJ.x_coordinate
        dy = self.EJ.y_coordinate - self.SJ.y_coordinate
        return np.arctan2(dy, dx)


class Support:
    def __init__(self, joint, support_type):
        self.joint = joint
        self.type = support_type


class Load:
    def __init__(self, joint, Fx, Fy):
        self.joint = joint
        self.Fx = float(Fx)
        self.Fy = float(Fy)


def analyze_truss(joints, members, supports, loads):
    n   = len(joints)
    dof = 2 * n

    joint_index = {j.ID: i for i, j in enumerate(joints)}

    K = np.zeros((dof, dof))
    F = np.zeros(dof)

    for mem in members:
        L     = mem.length()
        theta = mem.angle()
        c     = np.cos(theta)
        s     = np.sin(theta)
        k     = (mem.E * mem.A) / L

        k_local = k * np.array([
            [ c*c,  c*s, -c*c, -c*s],
            [ c*s,  s*s, -c*s, -s*s],
            [-c*c, -c*s,  c*c,  c*s],
            [-c*s, -s*s,  c*s,  s*s]
        ])

        i    = joint_index[mem.SJ.ID]
        j    = joint_index[mem.EJ.ID]
        dofs = [2*i, 2*i+1, 2*j, 2*j+1]

        for a in range(4):
            for b in range(4):
                K[dofs[a], dofs[b]] += k_local[a, b]

    for load in loads:
        i          = joint_index[load.joint.ID]
        F[2*i]    += load.Fx
        F[2*i+1]  += load.Fy

    constrained = []
    for sup in supports:
        i = joint_index[sup.joint.ID]
        if sup.type == 'pin':
            constrained += [2*i, 2*i+1]
        elif sup.type == 'roller':
            constrained += [2*i+1]

    free = [d for d in range(dof) if d not in constrained]

    K_ff = K[np.ix_(free, free)]
    F_f  = F[free]

    try:
        u_f = np.linalg.solve(K_ff, F_f)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Stiffness matrix is singular.\n"
            "Check that the truss is properly supported (at least one pin)."
        )

    u = np.zeros(dof)
    for idx, d in enumerate(free):
        u[d] = u_f[idx]

    for mem in members:
        L     = mem.length()
        theta = mem.angle()
        c, s  = np.cos(theta), np.sin(theta)
        i     = joint_index[mem.SJ.ID]
        j     = joint_index[mem.EJ.ID]

        delta     = (u[2*j] - u[2*i]) * c + (u[2*j+1] - u[2*i+1]) * s
        mem.force = (mem.E * mem.A / L) * delta

    F_internal = K @ u
    reactions  = {}
    for sup in supports:
        i  = joint_index[sup.joint.ID]
        rx = F_internal[2*i]   - F[2*i]   if sup.type == 'pin' else 0.0
        ry = F_internal[2*i+1] - F[2*i+1]
        reactions[sup.joint.ID] = (rx, ry)

    displacements = {
        j.ID: (u[2*joint_index[j.ID]], u[2*joint_index[j.ID]+1])
        for j in joints
    }

    return displacements, members, reactions


try:
    app.destroy()
except Exception:
    pass

app = tk.Tk()
app.title('Truss Solver')
app.geometry('1150x620')

app.protocol("WM_DELETE_WINDOW", app.destroy)

Joints            = []
listOfMembers     = []
Supports          = []
Loads             = []
List_of_joint_names  = []
List_of_Member_names = []

canvasFrame = tk.LabelFrame(app, text='Truss Diagram')
canvasFrame.grid(row=0, column=1, rowspan=10, padx=5, pady=5, sticky='nsew')
canvas = tk.Canvas(canvasFrame, width=680, height=560, bg='white')
canvas.pack()

SCALE  = 60
ORIGIN = (60, 500)


def world_to_canvas(x, y):
    cx = ORIGIN[0] + x * SCALE
    cy = ORIGIN[1] - y * SCALE
    return cx, cy


def draw_truss(displacements=None, scale_factor=200):
    canvas.delete('all')

    for i in range(16):
        x = ORIGIN[0] + i * SCALE
        canvas.create_line(x, 0, x, 560, fill='#e8e8e8')
        canvas.create_text(x, ORIGIN[1]+12, text=str(i), font=('Arial', 7), fill='gray')
    for i in range(10):
        y = ORIGIN[1] - i * SCALE
        canvas.create_line(0, y, 700, y, fill='#e8e8e8')
        if i > 0:
            canvas.create_text(ORIGIN[0]-18, y, text=str(i), font=('Arial', 7), fill='gray')

    canvas.create_text(ORIGIN[0]+320, ORIGIN[1]+24, text='x (m)', font=('Arial', 8), fill='gray')
    canvas.create_text(ORIGIN[0]-30, ORIGIN[1]-220, text='y\n(m)', font=('Arial', 8), fill='gray')

    for mem in listOfMembers:
        if mem == 0:
            continue
        x1, y1 = world_to_canvas(mem.SJ.x_coordinate, mem.SJ.y_coordinate)
        x2, y2 = world_to_canvas(mem.EJ.x_coordinate, mem.EJ.y_coordinate)
        canvas.create_line(x1, y1, x2, y2, fill='royalblue', width=3)
        mx, my = (x1+x2)/2, (y1+y2)/2
        canvas.create_text(mx, my-10, text=f'M{mem.ID}', font=('Arial', 8, 'bold'), fill='navy')

    if displacements:
        for mem in listOfMembers:
            if mem == 0:
                continue
            dx1, dy1 = displacements.get(mem.SJ.ID, (0, 0))
            dx2, dy2 = displacements.get(mem.EJ.ID, (0, 0))
            x1d, y1d = world_to_canvas(
                mem.SJ.x_coordinate + dx1 * scale_factor,
                mem.SJ.y_coordinate + dy1 * scale_factor
            )
            x2d, y2d = world_to_canvas(
                mem.EJ.x_coordinate + dx2 * scale_factor,
                mem.EJ.y_coordinate + dy2 * scale_factor
            )
            canvas.create_line(x1d, y1d, x2d, y2d, fill='red', width=2, dash=(5, 3))

    for j in Joints:
        if j == 0:
            continue
        cx, cy = world_to_canvas(j.x_coordinate, j.y_coordinate)
        canvas.create_oval(cx-6, cy-6, cx+6, cy+6, fill='black', outline='white', width=1)
        canvas.create_text(cx+10, cy-10, text=j.ID, font=('Arial', 9, 'bold'), fill='black')

    for sup in Supports:
        if sup == 0:
            continue
        cx, cy = world_to_canvas(sup.joint.x_coordinate, sup.joint.y_coordinate)
        if sup.type == 'pin':
            canvas.create_polygon(
                cx, cy, cx-12, cy+18, cx+12, cy+18,
                outline='darkgreen', fill='lightgreen'
            )
            canvas.create_line(cx-14, cy+18, cx+14, cy+18, fill='darkgreen', width=2)
        elif sup.type == 'roller':
            canvas.create_polygon(
                cx, cy, cx-12, cy+18, cx+12, cy+18,
                outline='darkgreen', fill='lightyellow'
            )
            canvas.create_oval(cx-6, cy+18, cx+6, cy+28, outline='darkgreen', fill='white')
            canvas.create_line(cx-14, cy+28, cx+14, cy+28, fill='darkgreen', width=2)

    for load in Loads:
        if load == 0:
            continue
        cx, cy = world_to_canvas(load.joint.x_coordinate, load.joint.y_coordinate)
        arr_scale = 0.025
        if load.Fx != 0:
            ex = cx + load.Fx * arr_scale
            canvas.create_line(cx, cy, ex, cy, arrow=tk.LAST, fill='darkorange', width=3)
            canvas.create_text(ex, cy-10, text=f'{load.Fx:.0f}N', font=('Arial', 7), fill='darkorange')
        if load.Fy != 0:
            ey = cy - load.Fy * arr_scale
            canvas.create_line(cx, cy, cx, ey, arrow=tk.LAST, fill='darkorange', width=3)
            canvas.create_text(cx+20, ey, text=f'{load.Fy:.0f}N', font=('Arial', 7), fill='darkorange')


def New_Model():
    global Joints, listOfMembers, Supports, Loads
    global List_of_joint_names, List_of_Member_names
    Joints            = []
    listOfMembers     = []
    Supports          = []
    Loads             = []
    List_of_joint_names  = []
    List_of_Member_names = []
    canvas.delete('all')

    framePrprts = tk.LabelFrame(app, text='Beam Properties')
    framePrprts.grid(row=0, column=0, padx=5, pady=5, sticky='nw')

    label1 = tk.Label(framePrprts, text='Number of Joints')
    label1.grid(row=0, column=0)
    Number_Of_Joints = tk.Entry(framePrprts, width=5)
    Number_Of_Joints.grid(row=0, column=1)

    def Joint_Proceed():
        global List_of_joint_names, Joints
        value = int(Number_Of_Joints.get())
        Joints = [0] * value
        List_of_joint_names = ['Joint ' + str(i+1) for i in range(value)]

        comboJoint = ttk.Combobox(framePrprts, values=List_of_joint_names, width=10)
        comboJoint.grid(row=0, column=3)

        def Joint_Selected(event):
            input_Frame = tk.LabelFrame(app, text='Supply ' + comboJoint.get() + ' information')
            input_Frame.grid(row=1, column=0, padx=5, pady=2, sticky='nw')

            ttk.Label(input_Frame, text='ID').grid(row=0, column=0)
            ID = ttk.Entry(input_Frame, width=6)
            ID.grid(row=0, column=1)

            ttk.Label(input_Frame, text='X-Coord (m)').grid(row=1, column=0)
            X = ttk.Entry(input_Frame, width=6)
            X.grid(row=1, column=1)

            ttk.Label(input_Frame, text='Y-Coord (m)').grid(row=2, column=0)
            Y = ttk.Entry(input_Frame, width=6)
            Y.grid(row=2, column=1)

            def Save():
                jointi    = comboJoint.get().split(' ')
                joint_ind = int(jointi[1]) - 1
                Joints[joint_ind] = Joint(ID.get(), X.get(), Y.get())
                draw_truss()

            ttk.Button(input_Frame, text='Save', command=Save).grid(row=3, column=1, pady=3)

        comboJoint.bind('<<ComboboxSelected>>', Joint_Selected)

    ttk.Button(framePrprts, text='Proceed', command=Joint_Proceed).grid(row=0, column=2)

    label2 = tk.Label(framePrprts, text='Number of Members')
    label2.grid(row=1, column=0)
    Number_Of_Members = tk.Entry(framePrprts, width=5)
    Number_Of_Members.grid(row=1, column=1)

    def member_proceed():
        global List_of_Member_names, listOfMembers
        value = int(Number_Of_Members.get())
        listOfMembers     = [0] * value
        List_of_Member_names = ['Member ' + str(i+1) for i in range(value)]

        comboMember = ttk.Combobox(framePrprts, values=List_of_Member_names, width=10)
        comboMember.grid(row=1, column=3)

        def Member_Selected(event):
            top = tk.Toplevel()
            top.title('Member Information')
            frMember = ttk.LabelFrame(top, text='Supply Member Info')
            frMember.grid(row=0, column=0, padx=10, pady=10)

            ttk.Label(frMember, text='Member ID').grid(row=0, column=0, sticky='e')
            en_ID = ttk.Entry(frMember, width=6)
            en_ID.grid(row=0, column=1)

            ttk.Label(frMember, text='E (GPa)').grid(row=1, column=0, sticky='e')
            en_E = ttk.Entry(frMember, width=8)
            en_E.insert(0, '200')
            en_E.grid(row=1, column=1)

            ttk.Label(frMember, text='A (cm²)').grid(row=2, column=0, sticky='e')
            en_A = ttk.Entry(frMember, width=8)
            en_A.insert(0, '10')
            en_A.grid(row=2, column=1)

            ttk.Label(frMember, text='Start Joint').grid(row=3, column=0, sticky='e')
            comboStart = ttk.Combobox(frMember, values=List_of_joint_names, width=10)
            comboStart.grid(row=3, column=1)

            ttk.Label(frMember, text='End Joint').grid(row=4, column=0, sticky='e')
            comboEnd = ttk.Combobox(frMember, values=List_of_joint_names, width=10)
            comboEnd.grid(row=4, column=1)

            def saveMember():
                memi_parts = comboMember.get().split(' ')
                memi_ind   = int(memi_parts[1]) - 1

                strti_parts = comboStart.get().split(' ')
                strti_ind   = int(strti_parts[1]) - 1

                endi_parts = comboEnd.get().split(' ')
                endi_ind   = int(endi_parts[1]) - 1

                E_val = float(en_E.get()) * 1e9
                A_val = float(en_A.get()) * 1e-4

                listOfMembers[memi_ind] = Member(
                    en_ID.get(),
                    Joints[strti_ind],
                    Joints[endi_ind],
                    E_val,
                    A_val
                )
                draw_truss()
                top.destroy()

            ttk.Button(frMember, text='Save', command=saveMember).grid(
                row=5, column=1, pady=5)

        comboMember.bind('<<ComboboxSelected>>', Member_Selected)

    ttk.Button(framePrprts, text='Proceed', command=member_proceed).grid(row=1, column=2)

    frameSupports = tk.LabelFrame(app, text='Supports')
    frameSupports.grid(row=2, column=0, padx=5, pady=3, sticky='nw')

    ttk.Label(frameSupports, text='Joint').grid(row=0, column=0)
    comboSupJoint = ttk.Combobox(frameSupports, width=10,
                                  postcommand=lambda: comboSupJoint.configure(
                                      values=List_of_joint_names))
    comboSupJoint.grid(row=0, column=1)

    ttk.Label(frameSupports, text='Type').grid(row=0, column=2)
    comboSupType = ttk.Combobox(frameSupports, values=['pin', 'roller'], width=8)
    comboSupType.grid(row=0, column=3)

    sup_listbox = tk.Listbox(frameSupports, width=22, height=4)
    sup_listbox.grid(row=1, column=0, columnspan=4, pady=3, padx=3)

    def refresh_sup_listbox():
        sup_listbox.delete(0, tk.END)
        for sup in Supports:
            sup_listbox.insert(tk.END, f'{sup.joint.ID}  -  {sup.type}')

    def AddSupport():
        sel_text = comboSupJoint.get()
        sup_type = comboSupType.get()

        if not sel_text or not sup_type:
            messagebox.showwarning("Missing input",
                "Please select both a joint and a support type.")
            return

        parts = sel_text.split(' ')
        if len(parts) < 2:
            messagebox.showwarning("Invalid selection",
                "Please choose a joint from the dropdown.")
            return

        joint_ind = int(parts[1]) - 1
        if Joints[joint_ind] == 0:
            messagebox.showwarning("Warning", "That joint has not been saved yet.")
            return

        for i, sup in enumerate(Supports):
            if sup.joint.ID == Joints[joint_ind].ID:
                Supports.pop(i)
                break

        Supports.append(Support(Joints[joint_ind], sup_type))
        refresh_sup_listbox()
        draw_truss()

    def RemoveSupport():
        sel = sup_listbox.curselection()
        if not sel:
            messagebox.showwarning("Nothing selected",
                "Click a support in the list first.")
            return
        Supports.pop(sel[0])
        refresh_sup_listbox()
        draw_truss()

    ttk.Button(frameSupports, text='Add / Update',
               command=AddSupport).grid(row=0, column=4, padx=3)
    ttk.Button(frameSupports, text='Remove Selected',
               command=RemoveSupport).grid(row=1, column=4, padx=3)

    frameLoads = tk.LabelFrame(app, text='Applied Loads')
    frameLoads.grid(row=3, column=0, padx=5, pady=3, sticky='nw')

    ttk.Label(frameLoads, text='Joint').grid(row=0, column=0)
    comboLoadJoint = ttk.Combobox(frameLoads, width=10,
                                   postcommand=lambda: comboLoadJoint.configure(
                                       values=List_of_joint_names))
    comboLoadJoint.grid(row=0, column=1)

    ttk.Label(frameLoads, text='Fx (N)').grid(row=1, column=0)
    en_Fx = ttk.Entry(frameLoads, width=10)
    en_Fx.insert(0, '0')
    en_Fx.grid(row=1, column=1)

    ttk.Label(frameLoads, text='Fy (N)').grid(row=2, column=0)
    en_Fy = ttk.Entry(frameLoads, width=10)
    en_Fy.insert(0, '0')
    en_Fy.grid(row=2, column=1)

    load_listbox = tk.Listbox(frameLoads, width=26, height=4)
    load_listbox.grid(row=4, column=0, columnspan=3, pady=3, padx=3)

    def refresh_load_listbox():
        load_listbox.delete(0, tk.END)
        for ld in Loads:
            load_listbox.insert(
                tk.END, f'{ld.joint.ID}  Fx={ld.Fx:.1f}  Fy={ld.Fy:.1f}')

    def load_selected(event):
        sel = load_listbox.curselection()
        if not sel:
            return
        ld = Loads[sel[0]]
        for name in List_of_joint_names:
            parts = name.split(' ')
            idx   = int(parts[1]) - 1
            if Joints[idx] != 0 and Joints[idx].ID == ld.joint.ID:
                comboLoadJoint.set(name)
                break
        en_Fx.delete(0, tk.END); en_Fx.insert(0, str(ld.Fx))
        en_Fy.delete(0, tk.END); en_Fy.insert(0, str(ld.Fy))

    load_listbox.bind('<<ListboxSelect>>', load_selected)

    def AddLoad():
        sel_text = comboLoadJoint.get()
        if not sel_text:
            messagebox.showwarning("Missing input", "Please select a joint.")
            return

        parts = sel_text.split(' ')
        if len(parts) < 2:
            messagebox.showwarning("Invalid selection",
                "Please choose a joint from the dropdown.")
            return

        joint_ind = int(parts[1]) - 1
        if Joints[joint_ind] == 0:
            messagebox.showwarning("Warning", "That joint has not been saved yet.")
            return

        for i, ld in enumerate(Loads):
            if ld.joint.ID == Joints[joint_ind].ID:
                Loads.pop(i)
                break

        Loads.append(Load(Joints[joint_ind], en_Fx.get(), en_Fy.get()))
        refresh_load_listbox()
        draw_truss()

    def RemoveLoad():
        sel = load_listbox.curselection()
        if not sel:
            messagebox.showwarning("Nothing selected",
                "Click a load in the list first.")
            return
        Loads.pop(sel[0])
        refresh_load_listbox()
        draw_truss()

    ttk.Button(frameLoads, text='Add / Update Load',
               command=AddLoad).grid(row=3, column=1, pady=3)
    ttk.Button(frameLoads, text='Remove Selected',
               command=RemoveLoad).grid(row=3, column=2, padx=3)

    frameAnalyze = tk.LabelFrame(app, text='Analysis')
    frameAnalyze.grid(row=4, column=0, padx=5, pady=3, sticky='nw')

    def run_analysis():
        try:
            valid_joints  = [j for j in Joints        if j != 0]
            valid_members = [m for m in listOfMembers  if m != 0]

            if not valid_joints:
                messagebox.showwarning("Incomplete", "No joints defined."); return
            if not valid_members:
                messagebox.showwarning("Incomplete", "No members defined."); return
            if not Supports:
                messagebox.showwarning("Incomplete", "No supports defined."); return
            if not Loads:
                messagebox.showwarning("Incomplete", "No loads defined."); return

            displacements, solved_members, reactions = analyze_truss(
                valid_joints, valid_members, Supports, Loads
            )

            draw_truss(displacements=displacements, scale_factor=200)

            res_win = tk.Toplevel()
            res_win.title('Analysis Results')

            ttk.Label(res_win, text='Member Forces',
                      font=('Arial', 10, 'bold')).grid(row=0, column=0, columnspan=3, pady=6)
            for col, hdr in enumerate(['Member', 'Force (kN)', 'State']):
                ttk.Label(res_win, text=hdr, font=('Arial', 9, 'bold')).grid(
                    row=1, column=col, padx=10)

            for r, mem in enumerate(solved_members, start=2):
                force_kN = mem.force / 1000
                state    = 'Tension'     if mem.force >= 0 else 'Compression'
                colour   = 'royalblue'   if mem.force >= 0 else 'red'
                ttk.Label(res_win, text=f'M{mem.ID}').grid(row=r, column=0)
                ttk.Label(res_win, text=f'{force_kN:.4f}').grid(row=r, column=1)
                ttk.Label(res_win, text=state, foreground=colour).grid(row=r, column=2)

            r0 = len(solved_members) + 3
            ttk.Label(res_win, text='Support Reactions',
                      font=('Arial', 10, 'bold')).grid(row=r0, column=0, columnspan=3, pady=6)
            for col, hdr in enumerate(['Joint', 'Rx (kN)', 'Ry (kN)']):
                ttk.Label(res_win, text=hdr, font=('Arial', 9, 'bold')).grid(
                    row=r0+1, column=col, padx=10)
            for i, (jid, (rx, ry)) in enumerate(reactions.items()):
                ttk.Label(res_win, text=jid).grid(row=r0+2+i, column=0)
                ttk.Label(res_win, text=f'{rx/1000:.4f}').grid(row=r0+2+i, column=1)
                ttk.Label(res_win, text=f'{ry/1000:.4f}').grid(row=r0+2+i, column=2)

            d0 = r0 + 2 + len(reactions) + 1
            ttk.Label(res_win, text='Joint Displacements',
                      font=('Arial', 10, 'bold')).grid(row=d0, column=0, columnspan=3, pady=6)
            for col, hdr in enumerate(['Joint', 'u (mm)', 'v (mm)']):
                ttk.Label(res_win, text=hdr, font=('Arial', 9, 'bold')).grid(
                    row=d0+1, column=col, padx=10)
            for i, (jid, (ux, uy)) in enumerate(displacements.items()):
                ttk.Label(res_win, text=jid).grid(row=d0+2+i, column=0)
                ttk.Label(res_win, text=f'{ux*1000:.6f}').grid(row=d0+2+i, column=1)
                ttk.Label(res_win, text=f'{uy*1000:.6f}').grid(row=d0+2+i, column=2)

        except Exception as e:
            messagebox.showerror("Analysis Error", str(e))

    ttk.Button(frameAnalyze, text='▶  Analyze Truss',
               command=run_analysis).grid(row=0, column=0, padx=10, pady=6)

    frameLegend = tk.LabelFrame(app, text='Legend')
    frameLegend.grid(row=5, column=0, padx=5, pady=3, sticky='nw')
    items = [
        ('royalblue', '─── Original shape'),
        ('red',       '- - Deformed shape (×200 scale)'),
        ('darkgreen', '▲   Pin support (fixes x & y)'),
        ('olive',     '▲○  Roller support (fixes y only)'),
        ('darkorange','→   Applied load'),
    ]
    for i, (colour, text) in enumerate(items):
        ttk.Label(frameLegend, text=text, foreground=colour).grid(
            row=i, column=0, sticky='w', padx=4)


menuBar = tk.Menu(app)
app.configure(menu=menuBar)
fileMenu = tk.Menu(menuBar, tearoff=0)
menuBar.add_cascade(label='File', menu=fileMenu)
fileMenu.add_command(label='New File...', command=New_Model)


class civil2():
    def __init__(self, ID, Name):
        self.RefNo = ID
        self.Name  = Name

student1 = civil2('21095292', 'Esinam')
student2 = civil2('21106243', 'Ali')


app.mainloop()