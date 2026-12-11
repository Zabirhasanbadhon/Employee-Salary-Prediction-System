"""SalaryPredict AI - desktop salary prediction app."""
import logging, sqlite3, threading, time
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).parent
for folder in ("data", "models", "database"):
    (ROOT / folder).mkdir(exist_ok=True)
MODEL, DB = ROOT / "models/model.joblib", ROOT / "database/salarypredict.db"
logging.basicConfig(filename=ROOT / "app.log", level=logging.INFO)

GREEN, DARK, LIGHT, BG, TEXT, MUTED = "#16A36A", "#087A50", "#E6F7EF", "#F7FAF8", "#1E293B", "#64748B"
NUMS = ["age", "experience"]
CATS = ["education", "job_title", "department", "employment_type", "company_size", "location"]
FEATURES = NUMS + CATS


def label(name):
    return name.replace("_", " ").title()


def query(sql, args=()):
    con = sqlite3.connect(DB)
    try:
        con.execute("PRAGMA foreign_keys=ON")
        with con:
            return con.execute(sql, args).fetchall()
    finally:
        con.close()


def init_db():
    query("""CREATE TABLE IF NOT EXISTS employees(id TEXT PRIMARY KEY, name TEXT, age REAL,
        education TEXT, job_title TEXT, department TEXT, experience REAL, employment_type TEXT,
        company_size TEXT, location TEXT)""")
    query("""CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY, employee_id TEXT NOT NULL
        REFERENCES employees(id), annual REAL CHECK(annual>=0), currency TEXT, model TEXT, date TEXT)""")


def sample_data(n=600):
    """Clearly synthetic demonstration data. It does not describe any real labour market."""
    r = np.random.default_rng(42)
    edu = {"High School": 0, "Diploma": 3000, "Bachelor's Degree": 10000, "Master's Degree": 18000, "PhD": 27000, "Other": 2000}
    job = {"Analyst": 48000, "Software Engineer": 68000, "HR Specialist": 45000, "Manager": 80000, "Data Scientist": 76000}
    df = pd.DataFrame({k: r.choice(list(v), n) for k, v in {
        "education": edu, "job_title": job, "department": ["IT", "HR", "Finance", "Sales", "Operations"],
        "employment_type": ["Full-Time", "Part-Time", "Contract", "Freelance"],
        "company_size": ["Small", "Medium", "Large"], "location": ["On-site", "Hybrid", "Remote"]}.items()})
    df["age"] = r.integers(21, 61, n)
    df["experience"] = (r.random(n) * (df.age - 20)).astype(int)
    pay = df.job_title.map(job) + df.education.map(edu) + df.experience * 1900 + r.normal(0, 5000, n)
    df["salary"] = (pay * np.where(df.employment_type == "Part-Time", .55, 1)).round()
    df.to_csv(ROOT / "data/sample_employee_salary.csv", index=False)
    return df


def clean_inputs(row):
    out = {}
    for k in CATS:
        v = row.get(k)
        if pd.isna(v) or not str(v).strip():
            raise ValueError(f"{label(k)} is required.")
        out[k] = str(v).strip()
    for k in NUMS:
        try:
            out[k] = float(row.get(k))
        except (TypeError, ValueError):
            raise ValueError(f"{label(k)} must be a number.")
    if not 16 <= out["age"] <= 75:
        raise ValueError("Age must be between 16 and 75.")
    if not 0 <= out["experience"] <= out["age"] - 14:
        raise ValueError("Experience must be 0 or more and no greater than age minus 14.")
    return out


def train(df, name, currency):
    df = df.rename(columns=lambda c: str(c).strip().lower().replace(" ", "_"))
    missing = [c for c in FEATURES + ["salary"] if c not in df]
    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(missing))
    df = df[FEATURES + ["salary"]].drop_duplicates().copy()
    for c in NUMS + ["salary"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATS:
        df[c] = df[c].map(lambda v: str(v).strip() if pd.notna(v) else np.nan).astype(object)
    df = df[df.salary > 0]
    if len(df) < 30:
        raise ValueError("At least 30 unique rows with a positive salary are required.")
    xtr, xte, ytr, yte = train_test_split(df[FEATURES], df.salary, test_size=.2, random_state=42)
    models = {"Linear Regression": LinearRegression(),
              "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
              "Random Forest": RandomForestRegressor(150, random_state=42),
              "Extra Trees": ExtraTreesRegressor(150, random_state=42),
              "Gradient Boosting": GradientBoostingRegressor(random_state=42)}
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=200, learning_rate=.05, random_state=42)
    except Exception:
        logging.info("XGBoost unavailable; skipped")
    results, fitted = [], {}
    for title, model in models.items():
        prep = ColumnTransformer([
            ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMS),
            ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                              ("hot", OneHotEncoder(handle_unknown="ignore"))]), CATS)])
        pipe = Pipeline([("prep", prep), ("model", model)])
        start = time.time()
        cv = -cross_val_score(pipe, xtr, ytr, cv=5, scoring="neg_root_mean_squared_error").mean()
        pipe.fit(xtr, ytr)
        seconds = time.time() - start
        p = pipe.predict(xte)
        results.append((title, cv, mean_absolute_error(yte, p), mean_squared_error(yte, p) ** .5, r2_score(yte, p), seconds))
        fitted[title] = pipe
    best = min(results, key=lambda r: r[1])[0]
    pipe = fitted[best]
    imp = permutation_importance(pipe, xte, yte, n_repeats=5, random_state=42).importances_mean
    bundle = dict(pipe=pipe, name=best, results=results, currency=currency, dataset=name, rows=len(df),
                  date=f"{datetime.now():%Y-%m-%d %H:%M}",
                  residuals=np.quantile(yte - pipe.predict(xte), [.1, .9]),
                  factors=[label(FEATURES[i]) for i in np.argsort(imp)[::-1][:4]],
                  options={c: sorted(df[c].dropna().unique()) for c in CATS})
    joblib.dump(bundle, MODEL)
    return bundle


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("Employee Salary Prediction System")
        self.geometry("1180x740")
        self.minsize(980, 620)
        self.bundle, self.last, self.busy = None, None, False
        if MODEL.exists():
            try:
                self.bundle = joblib.load(MODEL)
            except Exception:
                logging.exception("Model load failed")
                messagebox.showwarning("Model", "The saved model could not be loaded. Please retrain it.")
        side = ctk.CTkFrame(self, width=220, fg_color="white", corner_radius=0)
        side.pack(side="left", fill="y")
        logo = Image.new("RGBA", (96, 96))
        draw = ImageDraw.Draw(logo)
        draw.rounded_rectangle((0, 0, 95, 95), 24, fill=GREEN)
        for x, h in ((20, 25), (41, 43), (62, 62)):
            draw.rounded_rectangle((x, 80 - h, x + 14, 80), 4, fill="white")
        ctk.CTkLabel(side, text="  ZaBir HaSan", image=ctk.CTkImage(logo, size=(34, 34)), compound="left",
                     font=("Segoe UI", 17, "bold"), text_color=TEXT).pack(padx=16, pady=22)
        self.nav = {}
        for page, fn in [("Dashboard", self.dashboard), ("Salary Prediction", self.predict_page),
                         ("Bulk Prediction", self.bulk_page), ("ML Model Center", self.model_page),
                         ("Prediction History", self.history_page)]:
            b = ctk.CTkButton(side, text=page, anchor="w", height=40, fg_color="transparent", text_color=TEXT,
                              hover_color=LIGHT, command=lambda p=page: self.show(p))
            b.pack(fill="x", padx=12, pady=3)
            self.nav[page] = (b, fn)
        ctk.CTkLabel(side, text="Version 1.0", text_color=MUTED).pack(side="bottom", pady=12)
        self.top = ctk.CTkLabel(self, text="", text_color=MUTED, anchor="e")
        self.top.pack(fill="x", padx=24, pady=(10, 0))
        self.body = None
        self.show("Dashboard")

    # ---------- shared widgets ----------
    def show(self, page):
        if self.body:
            self.body.destroy()
        self.last = None
        for name, (b, _) in self.nav.items():
            b.configure(fg_color=GREEN if name == page else "transparent",
                        text_color="white" if name == page else TEXT)
        status = f"Model: {self.bundle['name']}" if self.bundle else "Model: not trained"
        self.top.configure(text=f"{status}     {datetime.now():%d %b %Y}")
        self.body = ctk.CTkScrollableFrame(self, fg_color=BG)
        self.body.pack(fill="both", expand=True, padx=14, pady=8)
        self.text(page, 24, TEXT)
        self.nav[page][1]()

    def text(self, value, size=13, color=MUTED, parent=None):
        w = ctk.CTkLabel(parent or self.body, text=value, font=("Segoe UI", size, "bold" if size > 14 else "normal"),
                         text_color=color, justify="left", anchor="w", wraplength=820)
        w.pack(fill="x", padx=10, pady=4)
        return w

    def card(self):
        f = ctk.CTkFrame(self.body, fg_color="white", border_width=1, border_color="#E2E8F0", corner_radius=14)
        f.pack(fill="x", padx=10, pady=7)
        return f

    def button(self, parent, title, cmd, **pack):
        b = ctk.CTkButton(parent, text=title, command=cmd, fg_color=GREEN, hover_color=DARK, height=36)
        b.pack(**(pack or dict(side="left", padx=8, pady=10)))
        return b

    def table(self, columns, rows):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Treeview", rowheight=28, background="white")
        style.configure("Treeview.Heading", background=LIGHT, foreground=DARK)
        style.map("Treeview", background=[("selected", GREEN)])
        box = self.card()
        tree = ttk.Treeview(box, columns=columns, show="headings", height=9)
        for c in columns:
            tree.heading(c, text=c)
            tree.column(c, width=110)
        for r in rows:
            tree.insert("", "end", values=list(r))
        bar = ttk.Scrollbar(box, orient="horizontal", command=tree.xview)
        tree.configure(xscrollcommand=bar.set)
        tree.pack(fill="x", padx=10, pady=(10, 0))
        bar.pack(fill="x", padx=10, pady=(0, 10))
        return tree

    def background(self, job, done, message):
        if self.busy:
            return messagebox.showinfo("Please wait", "Another task is still running.")
        self.busy, out = True, {}
        status = self.text(message, color=DARK)

        def work():
            try:
                out["result"] = job()
            except Exception as e:
                logging.exception("Task failed")
                out["error"] = e

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def poll():
            if thread.is_alive():
                return self.after(150, poll)
            self.busy = False
            if status.winfo_exists():
                status.destroy()
            if "error" in out:
                messagebox.showerror("Task failed", str(out["error"]))
            else:
                done(out["result"])
        poll()

    def save_path(self, ext):
        return filedialog.asksaveasfilename(defaultextension=ext, filetypes=[(ext[1:].upper(), "*" + ext)])

    def export(self, df, ext):
        path = self.save_path(ext)
        if not path:
            return
        try:
            # Stop spreadsheet programs from running text cells as formulas
            df = df.apply(lambda s: s.map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v))
            df.to_excel(path, index=False) if ext == ".xlsx" else df.to_csv(path, index=False)
            messagebox.showinfo("Export", "File saved.")
        except Exception as e:
            logging.exception("Export failed")
            messagebox.showerror("Export failed", str(e))

    # ---------- pages ----------
    def dashboard(self):
        cur = self.bundle["currency"] if self.bundle else "USD"
        df = pd.DataFrame(query("""SELECT e.job_title, e.education, e.department, e.experience, p.annual,
            substr(p.date,1,7), p.employee_id FROM predictions p JOIN employees e ON e.id=p.employee_id
            WHERE p.currency=?""", (cur,)), columns=["job", "edu", "dept", "exp", "pay", "month", "emp"])
        money = lambda v: f"{cur} {v:,.0f}" if len(df) else "No data"
        row = self.card()
        for i, (k, v) in enumerate([("Employees", df.emp.nunique()), ("Predictions", len(df)),
                                    ("Average salary", money(df.pay.mean())), ("Highest", money(df.pay.max())),
                                    ("Lowest", money(df.pay.min())),
                                    ("Active model", self.bundle["name"] if self.bundle else "None")]):
            ctk.CTkLabel(row, text=f"{v}\n{k}", text_color=DARK, font=("Segoe UI", 15, "bold")).grid(
                row=i // 3, column=i % 3, pady=12, sticky="ew")
            row.columnconfigure(i % 3, weight=1)
        if df.empty:
            return self.text("No saved predictions yet. Train a model, then save a prediction to see charts here.")
        fig = Figure(figsize=(9, 8), facecolor="white", layout="constrained")
        axes = fig.subplots(3, 2).flat
        axes[0].hist(df.pay, color=GREEN)
        axes[0].set_title("Salary distribution")
        axes[1].scatter(df.exp, df.pay, color=GREEN)
        axes[1].set_title("Salary by experience")
        for ax, key, title in zip(list(axes)[2:5], ["edu", "job", "dept"], ["education", "job title", "department"]):
            df.groupby(key).pay.mean().plot.barh(ax=ax, color=GREEN, title=f"Average by {title}", ylabel="")
        df.month.value_counts().sort_index().plot.bar(ax=axes[5], color=DARK, title="Monthly predictions", rot=0)
        canvas = FigureCanvasTkAgg(fig, self.card())
        canvas.get_tk_widget().pack(fill="x", padx=8, pady=8)
        canvas.draw()
        self.text("Recent activity", 18, TEXT)
        self.table(["Employee ID", "Job title", "Experience", f"Annual ({cur})", "Date"], query(
            """SELECT e.id, e.job_title, e.experience, round(p.annual), p.date FROM predictions p
               JOIN employees e ON e.id=p.employee_id WHERE p.currency=? ORDER BY p.id DESC LIMIT 8""", (cur,)))
        self.button(self.body, "Open history", lambda: self.show("Prediction History"), anchor="w", padx=10)

    def predict_page(self):
        if not self.bundle:
            self.text("Train a model first.")
            return self.button(self.body, "Go to ML Model Center", lambda: self.show("ML Model Center"), anchor="w")
        b = self.bundle
        self.text(f"Dataset: {b['dataset']} | Currency: {b['currency']}")
        form, entries = self.card(), {}
        for i, key in enumerate(["employee_id", "name"] + FEATURES):
            cell = ctk.CTkFrame(form, fg_color="white")
            cell.grid(row=i // 2, column=i % 2, padx=14, pady=5, sticky="ew")
            form.columnconfigure(i % 2, weight=1)
            ctk.CTkLabel(cell, text=label(key), text_color=MUTED).pack(anchor="w")
            if key in CATS:
                w = ctk.CTkComboBox(cell, values=list(b["options"][key]), state="readonly")
                w.set(b["options"][key][0])
            else:
                w = ctk.CTkEntry(cell, placeholder_text="Optional" if key in ("employee_id", "name") else "")
            w.pack(fill="x")
            entries[key] = w
        actions = self.card()
        result = self.text("", 18, DARK)

        def predict():
            try:
                raw = {k: w.get() for k, w in entries.items()}
                x = clean_inputs(raw)
                value = max(0, float(b["pipe"].predict(pd.DataFrame([x]))[0]))
            except Exception as e:
                logging.exception("Prediction failed")
                return messagebox.showerror("Cannot predict", str(e))
            low, high = max(0, min(value, value + b["residuals"][0])), max(value, value + b["residuals"][1])
            level = "Entry" if x["experience"] < 3 else "Mid" if x["experience"] < 8 else "Senior"
            self.last = dict(x, name=raw["name"].strip(), value=value, low=low, high=high, level=level, saved=False,
                             id=raw["employee_id"].strip() or f"EMP-{datetime.now():%y%m%d%H%M%S%f}")
            c = b["currency"]
            result.configure(text=f"Annual: {c} {value:,.0f}\nMonthly: {c} {value / 12:,.0f}\n"
                             f"Typical range: {c} {low:,.0f} to {high:,.0f}\n{x['job_title']} | {level} level | {b['name']}\n"
                             f"Most influential model factors: {', '.join(b['factors'])}")

        def save():
            r = self.last
            if not r or r["saved"]:
                return messagebox.showinfo("Save", "Make a new prediction first.")
            try:
                keys = ["id", "name"] + FEATURES
                updates = ",".join(f"{k}=excluded.{k}" for k in keys[1:])
                query(f"INSERT INTO employees({','.join(keys)}) VALUES({','.join('?' * len(keys))}) "
                      f"ON CONFLICT(id) DO UPDATE SET {updates}", [r[k] for k in keys])
                query("INSERT INTO predictions(employee_id,annual,currency,model,date) VALUES(?,?,?,?,?)",
                      (r["id"], r["value"], b["currency"], b["name"], f"{datetime.now():%Y-%m-%d %H:%M}"))
                r["saved"] = True
                messagebox.showinfo("Save", f"Saved for {r['id']}.")
            except sqlite3.Error as e:
                logging.exception("Save failed")
                messagebox.showerror("Database error", str(e))

        def pdf():
            r = self.last
            if not r:
                return messagebox.showinfo("PDF", "Make a prediction first.")
            path = self.save_path(".pdf")
            if not path:
                return
            c, res = b["currency"], next(x for x in b["results"] if x[0] == b["name"])
            rows = [["Employee ID", r["id"]], ["Name", r["name"] or "Anonymous"]]
            rows += [[label(k), r[k]] for k in FEATURES]
            rows += [["Annual estimate", f"{c} {r['value']:,.0f}"], ["Monthly estimate", f"{c} {r['value'] / 12:,.0f}"],
                     ["Typical range", f"{c} {r['low']:,.0f} to {r['high']:,.0f}"], ["Model", b["name"]],
                     ["Test MAE / R2", f"{res[2]:,.0f} / {res[4]:.3f}"], ["Dataset", b["dataset"]],
                     ["Model factors", ", ".join(b["factors"])], ["Date", f"{datetime.now():%Y-%m-%d}"]]
            try:
                styles = getSampleStyleSheet()
                table = Table(rows, colWidths=[130, 330])
                table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.lightgrey),
                                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor(LIGHT))]))
                SimpleDocTemplate(path).build([
                    Paragraph("SalaryPredict AI: salary estimate", styles["Title"]), table, Spacer(1, 16),
                    Paragraph("This is a statistical estimate from the stated dataset, not a salary offer or "
                              "professional advice. Factors are model-wide and not causal.", styles["Normal"])])
                messagebox.showinfo("PDF", "Report saved.")
            except Exception as e:
                logging.exception("PDF failed")
                messagebox.showerror("PDF failed", str(e))

        for title, cmd in [("Predict salary", predict), ("Save prediction", save), ("Export PDF", pdf)]:
            self.button(actions, title, cmd)

    def model_page(self):
        bar = self.card()
        ctk.CTkLabel(bar, text="Dataset currency:").pack(side="left", padx=10)
        currency = ctk.CTkEntry(bar, width=70)
        currency.insert(0, "USD")
        currency.pack(side="left")

        def start(load, name, cur):
            if not cur:
                return messagebox.showerror("Currency", "Enter the salary currency.")
            self.background(lambda: train(load(), name, cur),
                            lambda bundle: (setattr(self, "bundle", bundle), self.show("ML Model Center")),
                            "Training and comparing models. This may take a minute...")

        def upload():
            path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
            if not path:
                return
            try:
                df = pd.read_csv(path)
            except Exception as e:
                return messagebox.showerror("Invalid dataset", str(e))
            info = (f"{len(df)} rows, {df.duplicated().sum()} duplicates, {df.isna().sum().sum()} missing values\n"
                    f"Columns: {', '.join(map(str, df.columns))}\n\nTrain on this dataset?")
            if messagebox.askyesno("Dataset check", info):
                start(lambda: df, Path(path).name, currency.get().strip().upper())

        self.button(bar, "Upload CSV and train", upload)
        self.button(bar, "Train on synthetic sample", lambda: start(sample_data, "SYNTHETIC demo data", "USD"))
        self.text("Required columns: " + ", ".join(FEATURES + ["salary"]) + " (salary is annual).")
        b = self.bundle
        if b:
            self.text(f"Active: {b['name']} | trained {b['date']} | {b['dataset']} | {b['rows']} rows", 16, DARK)
            self.table(["Model", "CV RMSE", "Test MAE", "Test RMSE", "Test R2", "Seconds"],
                       [(r[0], f"{r[1]:,.0f}", f"{r[2]:,.0f}", f"{r[3]:,.0f}", f"{r[4]:.3f}", f"{r[5]:.1f}")
                        for r in b["results"]])

    def bulk_page(self):
        if not self.bundle:
            return self.text("Train a model in the ML Model Center first.")
        b = self.bundle
        self.text("Upload CSV or Excel with columns: " + ", ".join(FEATURES))

        def upload():
            path = filedialog.askopenfilename(filetypes=[("Data", "*.csv *.xlsx")])
            if not path:
                return

            def job():
                df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
                df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
                missing = [c for c in FEATURES if c not in df]
                if missing:
                    raise ValueError("Missing columns: " + ", ".join(missing))
                notes, preds = [], []
                for row in df.to_dict("records"):
                    try:
                        x = clean_inputs(row)
                        preds.append(round(max(0, float(b["pipe"].predict(pd.DataFrame([x]))[0]))))
                        unknown = [k for k in CATS if x[k] not in b["options"][k]]
                        notes.append("Unseen: " + ", ".join(unknown) if unknown else "OK")
                    except ValueError as e:
                        preds.append(None)
                        notes.append(str(e))
                df[f"predicted_annual_{b['currency']}"], df["status"] = preds, notes
                return df

            def done(df):
                self.show("Bulk Prediction")
                valid = df[f"predicted_annual_{b['currency']}"].notna().sum()
                self.text(f"{len(df)} records: {valid} predicted, {len(df) - valid} invalid. First 200 shown.")
                self.table(list(df.columns), df.head(200).astype(object).fillna("").values.tolist())
                row = self.card()
                self.button(row, "Export Excel", lambda: self.export(df, ".xlsx"))
                self.button(row, "Export CSV", lambda: self.export(df, ".csv"))
            self.background(job, done, "Running predictions...")

        self.button(self.body, "Upload file", upload, anchor="w", padx=10)

    def history_page(self):
        columns = ["ID", "Employee ID", "Name", "Job title", "Experience", "Annual", "Monthly", "Currency", "Model", "Date"]
        search = ctk.CTkEntry(self.body, placeholder_text="Search ID, name, job title or date (YYYY-MM-DD)")
        search.pack(fill="x", padx=10, pady=5)
        tree = self.table(columns, [])

        def load(*_):
            term = f"%{search.get().strip()}%"
            tree.delete(*tree.get_children())
            for r in query("""SELECT p.id, e.id, e.name, e.job_title, e.experience, round(p.annual),
                    round(p.annual/12), p.currency, p.model, p.date FROM predictions p
                    JOIN employees e ON e.id=p.employee_id
                    WHERE e.id || ' ' || e.name || ' ' || e.job_title || ' ' || p.date LIKE ?
                    ORDER BY p.id DESC""", (term,)):
                tree.insert("", "end", values=r)

        def rows():
            ids = tree.selection() or tree.get_children()
            return pd.DataFrame([tree.item(i, "values") for i in ids], columns=columns)

        def delete():
            picked = tree.selection()
            if not picked:
                return messagebox.showinfo("Delete", "Select a record first.")
            if messagebox.askyesno("Delete", f"Delete {len(picked)} record(s)?"):
                for i in picked:
                    query("DELETE FROM predictions WHERE id=?", (tree.item(i, "values")[0],))
                load()

        search.bind("<KeyRelease>", load)
        bar = self.card()
        self.button(bar, "Export CSV", lambda: self.export(rows(), ".csv"))
        self.button(bar, "Export Excel", lambda: self.export(rows(), ".xlsx"))
        self.button(bar, "Delete selected", delete)
        self.text("Exports include the selected rows, or all listed rows if none are selected.")
        load()


if __name__ == "__main__":
    ctk.set_appearance_mode("light")
    init_db()
    App().mainloop()
