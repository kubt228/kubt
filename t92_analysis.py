#!/usr/bin/env python
# coding: utf-8
"""
T92 および T92+CpG モデル専用解析スクリプト

Tamura (1992) モデルとそのCpG拡張版を比較するためのスタンドアロンスクリプト。
フレームごとに異なるseedを使用して最適化の再現性問題を解決。

使用法:
    python t92_analysis.py <MAFファイルパス>
    python t92_analysis.py Objects/pseAzo_theVes_theSic_20250325_maflinked.txt
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from itertools import product
from scipy.optimize import differential_evolution
from scipy.linalg import expm
import time
import sys
import os

# ==========================================
# 1. MAFファイル読み込み
# ==========================================
class MafParser:
    def __init__(self, filepath):
        self.filepath = filepath
        self.sequences = defaultdict(list)

    def parse(self):
        """MAFファイルを読み込み、上位3種の配列を抽出"""
        print(f"MAFファイルを読み込んでいます: {self.filepath}")
        
        current_block_seqs = {}
        
        try:
            with open(self.filepath, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        self._process_block(current_block_seqs)
                        current_block_seqs = {}
                        continue
                    
                    if line.startswith('a'):
                        self._process_block(current_block_seqs)
                        current_block_seqs = {}
                        continue

                    if line.startswith('s'):
                        parts = line.split()
                        if len(parts) < 7: continue
                        
                        src = parts[1]
                        species = src.split('.')[0]
                        seq_text = parts[6]
                        current_block_seqs[species] = seq_text

                self._process_block(current_block_seqs)

        except FileNotFoundError:
            print(f"エラー: ファイル '{self.filepath}' が見つかりません。")
            return [], []

        final_seqs = {k: "".join(v) for k, v in self.sequences.items()}
        sorted_species = sorted(final_seqs.keys(), key=lambda k: len(final_seqs[k]), reverse=True)
        
        if len(sorted_species) < 3:
            print(f"警告: 生物種が3つ未満です ({len(sorted_species)}種)。")
            return [], []
        
        target_species = sorted_species[:3]
        print(f"解析対象の生物種: {target_species}")
        
        min_len = min(len(final_seqs[s]) for s in target_species)
        min_len = (min_len // 3) * 3
        
        seq_list = [final_seqs[s][:min_len].upper() for s in target_species]
        print(f"抽出された配列長: {min_len} bp")
        return target_species, seq_list

    def _process_block(self, block_seqs):
        if not block_seqs: return
        for sp, seq in block_seqs.items():
            self.sequences[sp].append(seq)


# ==========================================
# 2. 共通定数
# ==========================================
BASES = ['A', 'T', 'G', 'C']


# ==========================================
# 3. T92モデル（CpGなし）
# ==========================================
class T92Model:
    """標準的なT92モデル（CpGなし）
    
    Tamura (1992) の塩基置換モデル。
    GC含量の偏りを考慮したK2Pモデルの拡張。
    """
    def __init__(self):
        self.name = "T92 (Standard)"
        self.file_slug = "T92"
        self.triplets = ["".join(p) for p in product(BASES, repeat=3)]
        self.triplet_to_idx = {t: i for i, t in enumerate(self.triplets)}
        self.result = {}
        self.detailed_output = ""

    def run(self, seqs, frame_offset=0):
        start_time = time.time()
        
        # 開始位置をずらす
        target_seqs = [s[frame_offset:] for s in seqs]
        
        print(f"\n--- {self.name} [Frame {frame_offset}] 実行中 ---")
        print(f"  配列長: {len(target_seqs[0])} bp, トリプレット数: {len(target_seqs[0])//3}")
        
        res = self._optimize(target_seqs, frame_offset)
        
        alpha, beta, theta, t_a, t_b, t_c = res.x
        exec_time = time.time() - start_time
        
        self.result = {
            "LogLikelihood": -res.fun,
            "Parameters": f"α={alpha:.2f}, β={beta:.2f}, θ={theta:.2f}, t=[{t_a:.3f},{t_b:.3f},{t_c:.3f}]",
            "ExecutionTime": exec_time
        }
        
        report = []
        report.append(f"Analysis Frame: {frame_offset} (Triplets starting at index {frame_offset})")
        report.append(f"Model Description: T92 model (Tamura 1992, without CpG effects)")
        report.append(f"Final Log-Likelihood: {-res.fun:.6f}")
        report.append("-" * 20)
        report.append(f"  Alpha: {alpha:.6f}")
        report.append(f"  Beta:  {beta:.6f}")
        report.append(f"  Theta (GC content): {theta:.6f}")
        report.append(f"  t_a (Branch length A): {t_a:.6f}")
        report.append(f"  t_b (Branch length B): {t_b:.6f}")
        report.append(f"  t_c (Branch length C): {t_c:.6f}")
        report.append("-" * 20)
            
        self.detailed_output = "\n".join(report)
        return self.result

    def _get_rate_matrix(self, alpha, beta, theta):
        """T92モデルのレート行列を生成（64x64）"""
        Q = np.zeros((64, 64))
        pi_nuc = {'A':(1-theta)/2, 'T':(1-theta)/2, 'G':theta/2, 'C':theta/2}
        
        for i, src in enumerate(self.triplets):
            for j, dst in enumerate(self.triplets):
                if i == j: continue
                diffs = [(k, src[k], dst[k]) for k in range(3) if src[k] != dst[k]]
                if len(diffs) != 1: continue
                
                pos, u, v = diffs[0]
                is_transition = ({u, v} == {'A', 'G'}) or ({u, v} == {'C', 'T'})
                rate = alpha * pi_nuc[v] if is_transition else beta * pi_nuc[v]
                Q[i, j] = rate
                
        for i in range(64): Q[i, i] = -np.sum(Q[i, :])
        return Q

    def _calculate_ll(self, params, seqs):
        """対数尤度を計算"""
        alpha, beta, theta, t_a, t_b, t_c = params
        if not (0 < theta < 1): return 1e10
        if t_a <= 0 or t_b <= 0 or t_c <= 0: return 1e10
        
        Q = self._get_rate_matrix(alpha, beta, theta)
        try:
            P_a = expm(Q * t_a)
            P_b = expm(Q * t_b)
            P_c = expm(Q * t_c)
        except: return 1e10
        
        w, vl = np.linalg.eig(Q.T)
        idx = np.argmin(np.abs(w))
        stat_probs = np.real(vl[:, idx])
        stat_probs = np.maximum(stat_probs, 1e-20)
        stat_probs /= np.sum(stat_probs)
        
        total_ll = 0.0
        num_triplets = len(seqs[0]) // 3
        
        for k in range(num_triplets):
            start = k * 3
            indices = []
            valid = True
            for s in seqs:
                t = s[start:start+3]
                if t not in self.triplet_to_idx: valid=False; break
                indices.append(self.triplet_to_idx[t])
            
            if not valid: continue
            
            probs = P_a[:, indices[0]] * P_b[:, indices[1]] * P_c[:, indices[2]]
            site_prob = np.sum(stat_probs * probs)
            
            if site_prob > 1e-20:
                total_ll += np.log(site_prob)
            else:
                total_ll += -20.0
        
        return total_ll

    def _optimize(self, seqs, frame_offset):
        """Differential Evolutionによる最適化"""
        bounds = [
            (0.1, 50),     # alpha
            (0.1, 50),     # beta
            (0.2, 0.8),    # theta
            (0.01, 1.0),   # t_a
            (0.01, 1.0),   # t_b
            (0.01, 1.0)    # t_c
        ]
        
        # フレームごとに異なるseedを使用（再現性問題を解決）
        seed = 1 + frame_offset * 1000
        
        print(f"  [DEBUG] T92 Differential Evolution (seed={seed})")
        
        def objective(p):
            return -self._calculate_ll(p, seqs)
        
        result = differential_evolution(
            objective,
            bounds,
            maxiter=100,
            tol=1e-4,
            seed=seed,
            workers=1,
            updating='immediate',
            polish=True
        )
        
        x = result.x
        print(f"  [DEBUG] 結果: LL={-result.fun:.1f} | α={x[0]:.2f}, β={x[1]:.2f}, θ={x[2]:.2f} | success={result.success}")
        
        return result

    def save_to_txt(self, output_prefix, frame_label):
        """結果をテキストファイルに保存"""
        filename = f"{output_prefix}_{self.file_slug}_{frame_label}.txt"
        with open(filename, 'w') as f:
            f.write(f"=== Model: {self.name} ===\n")
            f.write(f"Frame/Pattern: {frame_label}\n")
            f.write(f"Data Source Prefix: {output_prefix}\n")
            f.write(f"Execution Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 50 + "\n")
            f.write(self.detailed_output)
        print(f"  -> 結果を保存しました: {filename}")


# ==========================================
# 4. T92+CpGモデル
# ==========================================
class T92CpGModel:
    """T92モデル + CpG高変異率パラメータ
    
    T92モデルにρパラメータを追加し、CpG部位での
    C→T / G→A 変異率の増加を考慮。
    """
    def __init__(self):
        self.name = "T92 + CpG (Triplets)"
        self.file_slug = "T92_CpG"
        self.triplets = ["".join(p) for p in product(BASES, repeat=3)]
        self.triplet_to_idx = {t: i for i, t in enumerate(self.triplets)}
        self.result = {}
        self.detailed_output = ""

    def run(self, seqs, frame_offset=0):
        start_time = time.time()
        
        target_seqs = [s[frame_offset:] for s in seqs]
        
        print(f"\n--- {self.name} [Frame {frame_offset}] 実行中 ---")
        print(f"  配列長: {len(target_seqs[0])} bp, トリプレット数: {len(target_seqs[0])//3}")
        
        res = self._optimize(target_seqs, frame_offset)
        
        alpha, beta, theta, rho, t_a, t_b, t_c = res.x
        exec_time = time.time() - start_time
        
        self.result = {
            "LogLikelihood": -res.fun,
            "Parameters": f"α={alpha:.2f}, β={beta:.2f}, θ={theta:.2f}, ρ={rho:.2f}, t=[{t_a:.3f},{t_b:.3f},{t_c:.3f}]",
            "ExecutionTime": exec_time
        }
        
        report = []
        report.append(f"Analysis Frame: {frame_offset} (Triplets starting at index {frame_offset})")
        report.append(f"Model Description: T92 model with Neighbor-Dependent (CpG) Effects")
        report.append(f"Final Log-Likelihood: {-res.fun:.6f}")
        report.append("-" * 20)
        report.append(f"  Alpha: {alpha:.6f}")
        report.append(f"  Beta:  {beta:.6f}")
        report.append(f"  Theta: {theta:.6f}")
        report.append(f"  Rho:   {rho:.6f}")
        report.append(f"  t_a (Branch length A): {t_a:.6f}")
        report.append(f"  t_b (Branch length B): {t_b:.6f}")
        report.append(f"  t_c (Branch length C): {t_c:.6f}")
        report.append("-" * 20)
        
        if rho > 1.5:
            report.append("=> CpG Hypermutability detected (Rho > 1.5).")
        else:
            report.append("=> No significant CpG hypermutability detected.")
            
        self.detailed_output = "\n".join(report)
        return self.result

    def _get_rate_matrix(self, alpha, beta, theta, rho):
        """T92+CpGモデルのレート行列を生成（64x64）"""
        Q = np.zeros((64, 64))
        pi_nuc = {'A':(1-theta)/2, 'T':(1-theta)/2, 'G':theta/2, 'C':theta/2}
        
        for i, src in enumerate(self.triplets):
            for j, dst in enumerate(self.triplets):
                if i == j: continue
                diffs = [(k, src[k], dst[k]) for k in range(3) if src[k] != dst[k]]
                if len(diffs) != 1: continue
                
                pos, u, v = diffs[0]
                is_transition = ({u, v} == {'A', 'G'}) or ({u, v} == {'C', 'T'})
                rate = alpha * pi_nuc[v] if is_transition else beta * pi_nuc[v]
                
                # CpG効果: CpG配列でのC→TおよびG→A変異を増幅
                if u == 'C' and v == 'T':
                    if (pos == 0 and src[1] == 'G') or (pos == 1 and src[2] == 'G'): 
                        rate *= rho
                if u == 'G' and v == 'A':
                    if (pos == 1 and src[0] == 'C') or (pos == 2 and src[1] == 'C'): 
                        rate *= rho
                
                Q[i, j] = rate
                
        for i in range(64): Q[i, i] = -np.sum(Q[i, :])
        return Q

    def _calculate_ll(self, params, seqs):
        """対数尤度を計算"""
        alpha, beta, theta, rho, t_a, t_b, t_c = params
        if not (0 < theta < 1): return 1e10
        if t_a <= 0 or t_b <= 0 or t_c <= 0: return 1e10
        
        Q = self._get_rate_matrix(alpha, beta, theta, rho)
        try:
            P_a = expm(Q * t_a)
            P_b = expm(Q * t_b)
            P_c = expm(Q * t_c)
        except: return 1e10
        
        w, vl = np.linalg.eig(Q.T)
        idx = np.argmin(np.abs(w))
        stat_probs = np.real(vl[:, idx])
        stat_probs = np.maximum(stat_probs, 1e-20)
        stat_probs /= np.sum(stat_probs)
        
        total_ll = 0.0
        num_triplets = len(seqs[0]) // 3
        
        for k in range(num_triplets):
            start = k * 3
            indices = []
            valid = True
            for s in seqs:
                t = s[start:start+3]
                if t not in self.triplet_to_idx: valid=False; break
                indices.append(self.triplet_to_idx[t])
            
            if not valid: continue
            
            probs = P_a[:, indices[0]] * P_b[:, indices[1]] * P_c[:, indices[2]]
            site_prob = np.sum(stat_probs * probs)
            
            if site_prob > 1e-20:
                total_ll += np.log(site_prob)
            else:
                total_ll += -20.0
        
        return total_ll

    def _optimize(self, seqs, frame_offset):
        """Differential Evolutionによる最適化"""
        bounds = [
            (0.1, 50),     # alpha
            (0.1, 50),     # beta
            (0.2, 0.8),    # theta
            (0.1, 100),    # rho
            (0.01, 1.0),   # t_a
            (0.01, 1.0),   # t_b
            (0.01, 1.0)    # t_c
        ]
        
        # フレームごとに異なるseedを使用
        seed = 2 + frame_offset * 1000
        
        print(f"  [DEBUG] T92+CpG Differential Evolution (seed={seed})")
        
        def objective(p):
            return -self._calculate_ll(p, seqs)
        
        result = differential_evolution(
            objective,
            bounds,
            maxiter=100,
            tol=1e-4,
            seed=seed,
            workers=1,
            updating='immediate',
            polish=True
        )
        
        x = result.x
        print(f"  [DEBUG] 結果: LL={-result.fun:.1f} | α={x[0]:.2f}, β={x[1]:.2f}, θ={x[2]:.2f}, ρ={x[3]:.1f} | success={result.success}")
        
        return result

    def save_to_txt(self, output_prefix, frame_label):
        """結果をテキストファイルに保存"""
        filename = f"{output_prefix}_{self.file_slug}_{frame_label}.txt"
        with open(filename, 'w') as f:
            f.write(f"=== Model: {self.name} ===\n")
            f.write(f"Frame/Pattern: {frame_label}\n")
            f.write(f"Data Source Prefix: {output_prefix}\n")
            f.write(f"Execution Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 50 + "\n")
            f.write(self.detailed_output)
        print(f"  -> 結果を保存しました: {filename}")


# ==========================================
# 5. メイン実行
# ==========================================
def main():
    if len(sys.argv) > 1:
        maf_file = sys.argv[1]
    else:
        print("使用法: python t92_analysis.py <MAFファイルパス>")
        print("例: python t92_analysis.py Objects/pseAzo_theVes_theSic_20250325_maflinked.txt")
        sys.exit(1)
    
    base_name = os.path.splitext(os.path.basename(maf_file))[0]
    
    parser = MafParser(maf_file)
    species, seqs = parser.parse()
    
    if not seqs:
        print("配列の読み込みに失敗しました。")
        sys.exit(1)
    
    print(f"\n解析対象データ長: {len(seqs[0])} bp")
    
    models = [
        T92Model(),
        T92CpGModel()
    ]
    
    results = []
    
    # 各フレームで実行
    for frame in range(3):
        print(f"\n{'='*60}")
        print(f"  Frame {frame} の解析開始")
        print(f"{'='*60}")
        
        for model in models:
            try:
                res = model.run(seqs, frame_offset=frame)
                res["Model"] = f"{model.name} (Frame {frame})"
                res["Frame"] = frame
                results.append(res)
                model.save_to_txt(base_name, f"Frame{frame}")
            except Exception as e:
                print(f"エラー ({model.name}, Frame {frame}): {e}")
                import traceback
                traceback.print_exc()
    
    # 結果表示
    print("\n" + "="*60)
    print("  T92 vs T92+CpG 比較結果")
    print("="*60)
    
    df = pd.DataFrame(results)
    df = df[["Model", "Frame", "LogLikelihood", "Parameters", "ExecutionTime"]]
    print(df.to_string(index=False))
    
    # CSV保存
    csv_filename = f"{base_name}_T92_comparison.csv"
    df.to_csv(csv_filename, index=False)
    print(f"\n結果を '{csv_filename}' に保存しました。")
    
    # T92 vs T92+CpG 比較サマリー
    print("\n" + "="*60)
    print("  対数尤度比較サマリー (T92+CpG - T92)")
    print("="*60)
    
    for frame in range(3):
        t92_ll = None
        t92cpg_ll = None
        for r in results:
            if r["Frame"] == frame:
                if "Standard" in r["Model"]:
                    t92_ll = r["LogLikelihood"]
                elif "CpG" in r["Model"]:
                    t92cpg_ll = r["LogLikelihood"]
        
        if t92_ll and t92cpg_ll:
            diff = t92cpg_ll - t92_ll
            better = "T92+CpG" if diff > 0 else "T92"
            print(f"  Frame {frame}: 差分 = {diff:+.1f} ({better}が良い)")


if __name__ == "__main__":
    main()
