import subprocess
import re
import statistics
import os

# --- Ρυθμίσεις Πειραμάτων ---
EXECUTABLE = "./spmv_omp"
# Μπορείς να αλλάξεις τις τιμές εδώ ανάλογα με το πόσο χρόνο έχεις
N_VALUES = [2000, 5000]          
SPARSITY_VALUES = [0.1, 0.9, 0.99] 
THREAD_VALUES = [1, 2, 4, 8] 
ITERATIONS = 10                  
REPEATS = 4                      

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
    # Εξαγωγή χρόνων από το output της C
    constr = re.search(r"CSR_Construction_Time:\s+(\d+\.\d+)", output_str)
    csr_mult = re.search(r"CSR_Multiplication_Time:\s+(\d+\.\d+)", output_str)
    dense_mult = re.search(r"Dense_Multiplication_Time:\s+(\d+\.\d+)", output_str)

    if constr and csr_mult and dense_mult:
        return float(constr.group(1)), float(csr_mult.group(1)), float(dense_mult.group(1))
    return None, None, None

def run_experiments():
    print(f"--- Starting Experiments (Repeats: {REPEATS}) ---")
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
                    res = subprocess.run(
                        [EXECUTABLE, str(n), str(sp), str(ITERATIONS), str(t)],
                        capture_output=True, text=True
                    )
                    c_time, m_time, d_time = parse_output(res.stdout)
                    
                    if c_time is not None:
                        temp_constr.append(c_time)
                        temp_csr_mult.append(m_time)
                        temp_dense_mult.append(d_time)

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

def save_to_csv():
    filename = "results.csv"
    print(f"Saving results to {filename}...")
    with open(filename, "w") as f:
        # Header του CSV
        f.write("N,Sparsity,Threads,CSR_Construction_Time,CSR_Multiplication_Time,Dense_Multiplication_Time\n")
        
        for r in results:
            # Χρησιμοποιούμε .6f για 6 δεκαδικά ψηφία ακρίβειας
            line = f"{r['N']},{r['Sparsity']},{r['Threads']},{r['CSR_Constr']:.6f},{r['CSR_Mult']:.6f},{r['Dense_Mult']:.6f}\n"
            f.write(line)
    
    print("Done! You can import results.csv into Excel to create your charts.")

if __name__ == "__main__":
    if not os.path.exists("spmv_omp.c") and not os.path.exists(EXECUTABLE):
        print("Error: spmv_omp.c not found.")
    else:
        compile_code()
        run_experiments()
        if results:
            save_to_csv()
        else:
            print("No results collected.")