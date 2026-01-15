import subprocess
import re
import statistics
import matplotlib.pyplot as plt
import os

# --- Ρυθμίσεις Πειραμάτων ---
EXECUTABLE = "./spmv_omp"
N_VALUES = [2000, 5000]          # Διαστάσεις πίνακα (μικρότερο δείγμα για ταχύτητα)
SPARSITY_VALUES = [0.1, 0.9, 0.99] # 10%, 90%, 99% μηδενικά
THREAD_VALUES = [1, 2, 4, 8, 16] # Αριθμός νημάτων
ITERATIONS = 10                  # Επαναλήψεις πολλαπλασιασμού
REPEATS = 4                      # Φορές εκτέλεσης κάθε πειράματος για μέσο όρο

# Δομή για αποθήκευση αποτελεσμάτων στη μνήμη
# results = [ { 'N': int, 'Sparsity': float, 'Threads': int, 
#               'CSR_Constr': float, 'CSR_Mult': float, 'Dense_Mult': float }, ... ]
results = []

def compile_code():
    print("--- Compiling C Code ---")
    try:
        subprocess.run(["make", "clean"], check=False, stdout=subprocess.DEVNULL)
        subprocess.run(["make"], check=True)
        print("Compilation successful.\n")
    except subprocess.CalledProcessError:
        print("Error: Compilation failed. Make sure you have the Makefile and spmv_omp.c")
        exit(1)

def parse_output(output_str):
    """Εξάγει τους χρόνους από το stdout του C προγράμματος."""
    # Regex για να πιάσουμε τα νούμερα από τα printf
    # Ψάχνουμε: "CSR_Construction_Time: 0.123456"
    constr = re.search(r"CSR_Construction_Time:\s+(\d+\.\d+)", output_str)
    csr_mult = re.search(r"CSR_Multiplication_Time:\s+(\d+\.\d+)", output_str)
    dense_mult = re.search(r"Dense_Multiplication_Time:\s+(\d+\.\d+)", output_str)

    if constr and csr_mult and dense_mult:
        return float(constr.group(1)), float(csr_mult.group(1)), float(dense_mult.group(1))
    return None, None, None

def run_experiments():
    print(f"--- Starting Experiments (Repeats per config: {REPEATS}) ---")
    total_experiments = len(N_VALUES) * len(SPARSITY_VALUES) * len(THREAD_VALUES)
    current_count = 0

    for n in N_VALUES:
        for sp in SPARSITY_VALUES:
            for t in THREAD_VALUES:
                current_count += 1
                print(f"[{current_count}/{total_experiments}] Running: N={n}, Sparsity={sp}, Threads={t}...", end="\r")
                
                temp_constr = []
                temp_csr_mult = []
                temp_dense_mult = []

                for _ in range(REPEATS):
                    # Κλήση του C προγράμματος
                    # args: <N> <Sparsity> <Iterations> <Threads>
                    res = subprocess.run(
                        [EXECUTABLE, str(n), str(sp), str(ITERATIONS), str(t)],
                        capture_output=True, text=True
                    )
                    
                    c_time, m_time, d_time = parse_output(res.stdout)
                    
                    if c_time is not None:
                        temp_constr.append(c_time)
                        temp_csr_mult.append(m_time)
                        temp_dense_mult.append(d_time)

                # Υπολογισμός Μέσου Όρου
                if temp_constr:
                    avg_data = {
                        'N': n,
                        'Sparsity': sp,
                        'Threads': t,
                        'CSR_Constr': statistics.mean(temp_constr),
                        'CSR_Mult': statistics.mean(temp_csr_mult),
                        'Dense_Mult': statistics.mean(temp_dense_mult)
                    }
                    results.append(avg_data)
    print("\n--- Experiments Finished ---\n")

def plot_scalability():
    """Γράφημα 1: Speedup vs Threads για CSR Multiplication"""
    print("Generating Scalability Plot...")
    
    # Θα σχεδιάσουμε για το μεγαλύτερο N και για ένα Sparsity (π.χ. 0.9)
    target_n = N_VALUES[-1]
    target_sp = 0.9
    
    subset = [r for r in results if r['N'] == target_n and r['Sparsity'] == target_sp]
    subset.sort(key=lambda x: x['Threads'])
    
    if not subset: return

    threads = [r['Threads'] for r in subset]
    times = [r['CSR_Mult'] for r in subset]
    
    # Speedup = T(1) / T(p)
    base_time = times[0] # Time with 1 thread
    speedup = [base_time / t for t in times]
    ideal = threads # Ideal linear speedup

    plt.figure(figsize=(10, 6))
    plt.plot(threads, speedup, marker='o', label='CSR Mult Speedup', linewidth=2)
    plt.plot(threads, ideal, '--', label='Ideal Speedup', color='gray')
    
    plt.title(f'CSR Multiplication Scalability (N={target_n}, Sparsity={target_sp})')
    plt.xlabel('Number of Threads')
    plt.ylabel('Speedup')
    plt.xticks(threads)
    plt.legend()
    plt.grid(True)
    plt.savefig('plot_scalability.png')
    print("Saved: plot_scalability.png")

def plot_csr_vs_dense():
    """Γράφημα 2: Σύγκριση CSR vs Dense για διάφορα Sparsities"""
    print("Generating Comparison Plot...")
    
    # Σταθερό N, Full Threads (π.χ. 8 ή 16)
    target_n = N_VALUES[-1]
    target_threads = THREAD_VALUES[-1] # Max threads
    
    subset = [r for r in results if r['N'] == target_n and r['Threads'] == target_threads]
    subset.sort(key=lambda x: x['Sparsity'])
    
    if not subset: return

    sparsities = [str(r['Sparsity']) for r in subset] # Ως strings για τον άξονα x
    csr_total_times = [r['CSR_Constr'] + r['CSR_Mult'] for r in subset] # Total cost
    dense_times = [r['Dense_Mult'] for r in subset]

    x = range(len(sparsities))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar([i - width/2 for i in x], dense_times, width, label='Dense Mult')
    plt.bar([i + width/2 for i in x], csr_total_times, width, label='CSR (Constr + Mult)')

    plt.xlabel('Sparsity')
    plt.ylabel('Time (seconds)')
    plt.title(f'Performance Comparison: Dense vs CSR (N={target_n}, Threads={target_threads})')
    plt.xticks(x, sparsities)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig('plot_csr_vs_dense.png')
    print("Saved: plot_csr_vs_dense.png")

if __name__ == "__main__":
    if not os.path.exists("spmv_omp.c") and not os.path.exists(EXECUTABLE):
        print("Error: spmv_omp.c not found.")
    else:
        compile_code()
        run_experiments()
        
        if results:
            plot_scalability()
            plot_csr_vs_dense()
        else:
            print("No results collected.")