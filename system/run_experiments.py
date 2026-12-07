"""Executa as simulações selecionadas; --dry-run apenas lista os comandos."""

# GUIA DO ESTUDO EM OUTRA MÁQUINA — POWERSHELL
# ==========================================
# Primeiro publique a develop no remoto, quando desejar: git push origin develop
# Na outra máquina (substitua <URL_DO_REPOSITORIO>), sem copiar a .venv:
#   git clone --branch develop <URL_DO_REPOSITORIO>
#   cd Defense_simulator_FL
# Se já clonou, use git switch develop e git pull --ff-only origin develop.
# Na raiz do projeto:
#   python -m venv .venv
#   .\.venv\Scripts\python.exe -m pip install --upgrade pip
#   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
#   .\.venv\Scripts\python.exe -m pip check
# Gerar somente a partição necessária (download automático do CIFAR-10):
#   cd dataset
#   ..\.venv\Scripts\python.exe generate_Cifar10.py noniid - dir --alpha 0.1 --num-clients 20 --seed 42 --output-dir Cifar10_dir01
#   cd ..\system
# Conferir as 15 combinações SEM treinar:
#   ..\.venv\Scripts\python.exe run_experiments.py --part 0.1 --atk attacks --rounds 20 --num-clients 20 --seed 42 --diagnostics --dry-run
# Iniciar os treinos NA OUTRA MÁQUINA (o terminal aponta a pasta matrix_...):
#   ..\.venv\Scripts\python.exe run_experiments.py --part 0.1 --atk attacks --rounds 20 --num-clients 20 --seed 42 --diagnostics --device cpu
# Gerar os 21 gráficos separados (42 arquivos PNG/PDF):
#   ..\.venv\Scripts\python.exe ..\plot\analyze_results.py --input-dir ..\results\matrix_EXEMPLO --plots comparison diagnostics
# --last-n 5 personaliza as tabelas para as últimas cinco rodadas; as curvas
# continuam mostrando todas. --rounds na análise sobrescreve a leitura HDF5/
# manifesto. Sem metadados suficientes, informe esse argumento explicitamente.
# No Linux, criar com python3 -m venv .venv; usar .venv/bin/python na raiz e
# ../.venv/bin/python em dataset/ e system/; usar / nos caminhos acima.
# Também pode executar bash run_experiments.sh com os mesmos argumentos.
# CUDA exige instalação compatível na máquina de destino; CPU é o padrão.
#
# LISTA DAS 15 SIMULAÇÕES (α=0.1, 20 clientes, 20 rodadas, seed 42):
# 01 simple/fedavg       02 simple/median       03 simple/trimmed_mean
# 04 simple/multikrum    05 simple/weak_dp
# 06 scaled/fedavg       07 scaled/median       08 scaled/trimmed_mean
# 09 scaled/multikrum    10 scaled/weak_dp
# 11 dba/fedavg          12 dba/median          13 dba/trimmed_mean
# 14 dba/multikrum       15 dba/weak_dp
# São execuções independentes; none não participa deste estudo. Uma semente
# é um estudo inicial: não permite estimar variação entre execuções.
#
# DIAGNÓSTICOS (sempre observacionais, sem fornecer rótulos à defesa):
# MultiKrum: descartados de cada grupo / recebidos daquele grupo.
# Trimmed Mean: coordenadas descartadas / coordenadas recebidas daquele grupo.
# Mediana: coordenadas escolhidas de cada grupo / total de parâmetros do modelo.
# Weak DP: média de 1 - fator de recorte em cada grupo, antes do ruído.
# FedAvg: ASR individual como referência sem filtragem.
# Somente MultiKrum exclui clientes; não interpretar os demais como detectores.
# Grupos vazios não viram zero. Empates da mediana registram o índice retornado
# pelo PyTorch, sem atribuir influência causal exclusiva a esse cliente.
# Cada ataque tem MTA/ASR com cinco curvas e cinco diagnósticos individuais.
# defense_diagnostics.csv fica na simulação; diagnostics_summary.csv em summary/.
# Legado sem diagnósticos mantém MTA/ASR e informa o diagnóstico ausente.
# CSVs parciais ficam fora da tabela final. Consulte validation_report.md.
#
# GUIA DE EXECUÇÃO
# ===============
# Execute os exemplos abaixo a partir de Defense_simulator_FL/system/.
# No PowerShell, use o Python da .venv sem precisar ativar o ambiente:
#   & ..\.venv\Scripts\python.exe run_experiments.py --help
# No Linux/Bash, use ../.venv/bin/python ou seu Python com as dependências.
# As interfaces run_experiments.ps1 e run_experiments.sh aceitam as mesmas opções.
#
# 1. CONFERIR SEM TREINAR (opção explícita)
#   & ..\.venv\Scripts\python.exe run_experiments.py --dry-run
# Com --dry-run, não inicia main.py, não cria pastas nem executa treino.
# Sem --dry-run, executa os treinos selecionados. A matriz completa contém
# 51 combinações sequenciais: 3 partições x (3 ataques x 5 defesas + 2 baselines).
#
# 2. ESCOLHER AS COMBINAÇÕES
# --part: all (padrão), iid, 0.5 ou 0.1. Use 0.5/0.1, não .5/.1.
# --atk:  all (padrão), attacks (simple/scaled/dba), none, simple, scaled ou dba.
# --def:  all (padrão), fedavg, median, trimmed_mean, multikrum ou weak_dp.
# Os filtros são independentes e podem ser combinados:
#   & ..\.venv\Scripts\python.exe run_experiments.py --part iid --dry-run
#   & ..\.venv\Scripts\python.exe run_experiments.py --part 0.5 --atk scaled --def median --dry-run
# O primeiro exemplo lista 17 combinações; o segundo, uma única combinação.
# Com --def all, none usa apenas fedavg e weak_dp. Uma defesa explícita é
# respeitada também para none (ex.: --atk none --def median).
#
# 3. INICIAR TREINOS SOMENTE APÓS CONCLUIR A FASE 5
# Retire --dry-run para iniciar a execução real. --execute é aceito por
# compatibilidade, mas não é necessário. --sanity-checked é opcional: apenas
# registra sua declaração de conclusão da Fase 5, sem bloquear a execução
# e sem verificar automaticamente seus resultados.
#   & ..\.venv\Scripts\python.exe run_experiments.py --part 0.5 --atk scaled --def median --device cpu
# Para executar a matriz completa, remova --part, --atk e --def do exemplo.
# --device: cpu (padrão) ou cuda. CUDA indisponível interrompe o executor antes
# do treino, sem fallback silencioso. DirectML não está implementado.
# --seed: 42 por padrão; altera o treino, sem recriar as partições existentes.
# --attack-start-round e --attack-end-round: 0 e 50 por padrão, inclusivos.
# Ex.: --attack-end-round 25 permite estudar persistência após cessar o ataque.
# Mantenha janela e hiperparâmetros iguais ao comparar ataques/defesas.
#
# 4. PROTOCOLO CONFIGURÁVEL
# --rounds 20 e --num-clients 10 são os padrões; --diagnostics ativa o registro.
# O estudo acima usa explicitamente 20 clientes. Participação 1.0; 2 épocas locais; taxa de
# aprendizado 0.01; lote 32; CNN/FedAvg; avaliação a cada rodada; uma execução.
# Proporção maliciosa 0.4; envenenamento 0.5; alvo 0; escala 5.0; trim_k=2;
# clip_norm=2.0; noise_std=0.01. Para alterar esses valores fixos, veja build_command.
# O laço avalia o modelo inicial em 0 e o modelo global sincronizado após cada
# agregação, de 1 até --rounds. Não há treino extra após a última avaliação.
# attack_round usa índice 0; o diagnóstico dessa atualização fica em round=1.
# Manifestos novos registram round_convention=post_aggregation_v1; resultados
# antigos não são reescritos e tinham uma agregação extra sem avaliação final.
#
# 5. RESULTADOS E CONTROLE
# Cada combinação cria results/sim_<dataUTC>_<dataset>_<ataque>_<defesa>_seed<N>/
# com manifest.json, train.log, exp_<combinação>.csv,
# <dataset>_FedAvg_matrix_0.h5 e FedAvg_server.pt; auxiliares ficam em items/.
# O manifesto guarda comando/configuração, estado, código de saída, duração e
# artefatos. results/matrix_<dataUTC>/manifest.json indexa todas as simulações.
# A data inclui microssegundos. Repetir uma combinação cria novas pastas.
# A saída do treino fica em train.log; o terminal informa progresso e caminhos.
# O executor para na primeira falha; preserva log, metadados e CSV parcial produzido.
# Não há retomada automática. O treino escreve diretamente nessa pasta desde
# o início: nenhum arquivo de simulação é criado na raiz de results/.
# main.py sem --output-dir também cria uma pasta sim_... automaticamente.
# Arquivos de execuções antigas não são movidos, apagados nem sobrescritos.
#
# 6. ANALISAR SEM TREINAR
# Substitua matrix_EXEMPLO pelo nome real informado pelo executor:
#   & ..\.venv\Scripts\python.exe ..\plot\analyze_results.py --input-dir ..\results\matrix_EXEMPLO
# Pode indicar uma pasta sim_... para análise individual. O formato antigo com
# csv/ também é aceito. O índice usa apenas as combinações selecionadas.
# Tabelas .md/.tex/.csv e validation_report.md ficam em <origem>/summary/.
# --output-dir personaliza essas tabelas/relatório, não o destino das figuras.
# Todos os gráficos ficam em plot/generated/<nome-da-pasta-de-origem>/, em PNG
# 300 dpi e PDF. Reanalisar a mesma origem atualiza figuras de mesmo nome.
# Curvas: um arquivo MTA e outro ASR para cada dataset/ataque/defesa.
# Barras e mapas de calor também separam MTA/ASR; tradeoff relaciona as métricas.
# Textos, eixos, limites e fontes: bloco PERSONALIZAÇÃO em analyze_results.py.
# --plots aceita curves, bars, heatmaps, tradeoff, comparison e diagnostics:
#   & ..\.venv\Scripts\python.exe ..\plot\analyze_results.py --input-dir ..\results\matrix_EXEMPLO --plots curves heatmaps
# curves: evolução de MTA/ASR por rodada; bars: médias finais e desvio temporal;
# heatmaps: ataque x defesa; tradeoff: ASR no eixo X e MTA no Y (preferível alto
# e à esquerda). Com manifesto, a faixa do ataque considera seu efeito em r+1.
# O total de rodadas vem do atributo global_rounds do HDF5 ou do manifesto/
# comando registrado. HDF5 legado sem orçamento usa o histórico cruzado com os
# IDs do CSV. --rounds permite sobrescrever o total, sem padrão fixo de rodadas.
# Só execuções completas e válidas entram nas tabelas. --last-n personaliza a
# janela final (padrão 10): com 20 rodadas e --last-n 5, resume 16–20.
# Exemplo de personalização (não executa treino):
#   python ../plot/analyze_results.py --input-dir ../results/matrix_EXEMPLO --rounds 20 --last-n 5
# Sem HDF5/metadados suficientes, informe --rounds explicitamente.
# Em HDF5 legado salvo após parada antecipada e sem orçamento registrado,
# --rounds deve informar o orçamento original para manter a execução como parcial.
# --include-partial-curves permite curvas parciais, sem incluí-las na tabela.
# O desvio é amostral entre as rodadas da janela escolhida, não entre sementes nem IC.
# MTA/ASR no CSV usam 0–1; figuras/tabelas usam %. Não há agregação automática
# entre matrizes/sementes. Dados ausentes não viram zero. Tempo por rodada,
# memória e acurácia por cliente/classe exigem instrumentação adicional; o
# manifesto registra apenas duração total por combinação.
# Dependências da análise, se necessário:
#   & ..\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Cifar10_iid", "Cifar10_dir05", "Cifar10_dir01")
PARTITIONS = dict(zip(("iid", "0.5", "0.1"), DATASETS))
ATTACKS = ("none", "simple", "scaled", "dba")
DEFENSES = ("fedavg", "median", "trimmed_mean", "multikrum", "weak_dp")


def experiment_matrix(part="all", attack="all", defense="all"):
    """Filtra a matriz; uma defesa explícita também permite baseline com ela."""
    if part not in ("all", *PARTITIONS) or attack not in ("all", "attacks", *ATTACKS) or defense not in ("all", *DEFENSES):
        raise ValueError("Filtro de partição, ataque ou defesa inválido.")
    datasets = DATASETS if part == "all" else (PARTITIONS[part],)
    attacks = ATTACKS if attack == "all" else ATTACKS[1:] if attack == "attacks" else (attack,)
    defenses = DEFENSES if defense == "all" else (defense,)
    return [(d, a, f) for d in datasets for a in attacks for f in defenses
            if a != "none" or defense != "all" or f in ("fedavg", "weak_dp")]


def selected_matrix(args):
    return experiment_matrix(getattr(args, "part", "all"), getattr(args, "attack", "all"), getattr(args, "defense", "all"))


def build_command(dataset, attack, defense, args, goal="matrix", output_dir=None):
    command = [
        sys.executable, "-u", "main.py", "-data", dataset, "-atk", attack,
        "-def", defense, "-gr", str(getattr(args, 'rounds', 20)),
        "-nc", str(getattr(args, 'num_clients', 10)), "-jr", "1.0",
        "-ls", "2", "-lr", "0.01", "-lbs", "32", "-m", "CNN",
        "-algo", "FedAvg", "-dev", args.device, "--seed", str(args.seed),
        "-eg", "1", "-t", "1", "-go", goal,
        "-mr", "0.4", "-pr", "0.5", "-tl", "0", "-sf", "5.0",
        "--attack_start_round", str(args.attack_start_round),
        "--attack_end_round", str(args.attack_end_round),
        "-trim", "2", "-clip", "2.0", "-sigma", "0.01",
    ]
    if output_dir is not None:
        command += ["--output-dir", str(output_dir)]
    if getattr(args, 'diagnostics', False):
        command.append('--diagnostics')
    return command


def preflight(args):
    for dataset in dict.fromkeys(d for d, _, _ in selected_matrix(args)):
        directory = ROOT / "dataset" / dataset
        if not (directory / "config.json").is_file() or any(
            not (directory / split / f"{i}.npz").is_file()
            for split in ("train", "test") for i in range(20)
        ):
            raise ValueError(f"Partição incompleta: {dataset}")
        config = json.loads((directory / "config.json").read_text())
        if config["num_clients"] != 20:
            raise ValueError(f"A partição {dataset} não possui 20 clientes.")
        if getattr(args, 'num_clients', 10) > config['num_clients']:
            raise ValueError(f"Clientes solicitados excedem a partição {dataset}.")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA indisponível. Selecione --device cpu; não haverá fallback silencioso.")


def execute_matrix(args):
    matrix = selected_matrix(args)
    preflight(args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "results" / f"matrix_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "layout_version": 4, "created_utc": stamp, "seed": args.seed, "device": args.device,
        "global_rounds": getattr(args, 'rounds', 20), "num_clients": getattr(args, 'num_clients', 10),
        "diagnostics": getattr(args, 'diagnostics', False), "round_convention": "post_aggregation_v1",
        "sanity_confirmed_by_operator": getattr(args, "sanity_checked", False),
        "filters": {"part": getattr(args, "part", "all"), "attack": getattr(args, "attack", "all"), "defense": getattr(args, "defense", "all")},
        "planned_experiments": [dict(dataset=d, attack=a, defense=f) for d, a, f in matrix],
        "attack_start_round": args.attack_start_round,
        "attack_end_round": args.attack_end_round, "experiments": [],
    }
    manifest_path = output / "manifest.json"

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save_manifest()
    print(f"Resultados e logs: {output}", flush=True)
    for number, (dataset, attack, defense) in enumerate(matrix, 1):
        slug = f"{dataset}_{attack}_{defense}"
        simulation = ROOT / "results" / f"sim_{stamp}_{slug}_seed{args.seed}"
        simulation.mkdir(exist_ok=False)
        command = build_command(dataset, attack, defense, args, output_dir=simulation)
        entry = {"dataset": dataset, "attack": attack, "defense": defense,
                 "command": command, "status": "running", "directory": f"../{simulation.name}"}
        manifest["experiments"].append(entry)

        def save_simulation_manifest():
            metadata = {key: value for key, value in manifest.items() if key not in ("experiments", "planned_experiments")}
            metadata["planned_experiments"] = [dict(dataset=dataset, attack=attack, defense=defense)]
            metadata["experiments"] = [{key: value for key, value in entry.items() if key != "directory"}]
            metadata["matrix_manifest"] = f"../{output.name}/manifest.json"
            (simulation / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        save_manifest()
        save_simulation_manifest()
        print(f"[{number}/{len(matrix)}] {slug}", flush=True)
        print(f"Pasta da simulação: {simulation}", flush=True)
        started = datetime.now(timezone.utc)
        interrupted = False
        try:
            with (simulation / "train.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=ROOT / "system", stdout=log, stderr=subprocess.STDOUT)
            code = completed.returncode
        except KeyboardInterrupt:
            code, interrupted = 130, True
        except OSError as exc:
            entry["error"] = str(exc)
            code = 1
        entry.update(exit_code=code, seconds=(datetime.now(timezone.utc) - started).total_seconds(),
                     status="complete" if code == 0 else "failed")
        entry["artifacts"] = [path.relative_to(simulation).as_posix() for path in sorted(simulation.rglob("*"))
                              if path.is_file() and path != simulation / "manifest.json"]
        save_manifest()
        save_simulation_manifest()
        if code:
            print(f"{'Interrompido' if interrupted else 'Falha'} em {slug}. Consulte o log; a matriz foi parada.", file=sys.stderr)
            return code
    print(f"Matriz concluída. Analise com: \"{sys.executable}\" \"{ROOT / 'plot' / 'analyze_results.py'}\" --input-dir \"{output}\"")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Executa as combinações selecionadas (comportamento padrão; opção mantida por compatibilidade).")
    mode.add_argument("--dry-run", action="store_true", help="Apenas lista os comandos, sem treino nem gravação.")
    parser.add_argument("--sanity-checked", action="store_true", help="Declaração opcional de conclusão da Fase 5, registrada no manifesto.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--part", choices=("all", *PARTITIONS), default="all", help="Partição: iid, 0.5 ou 0.1; padrão: all (todas).")
    parser.add_argument("--atk", dest="attack", choices=("all", "attacks", *ATTACKS), default="all", help="all inclui baselines; attacks seleciona simple, scaled e dba; ou escolha um ataque.")
    parser.add_argument('--rounds', type=int, default=20, help='Total de agregações por simulação (padrão: 20; mínimo: 2).')
    parser.add_argument('--num-clients', type=int, default=10, help='Clientes utilizados da partição de 20 clientes (padrão: 10).')
    parser.add_argument('--diagnostics', action='store_true', help='Grava decisões das defesas por cliente e rodada na pasta individual.')
    parser.add_argument("--def", dest="defense", choices=("all", *DEFENSES), default="all", help="Seleciona uma defesa; padrão: all (todas).")
    parser.add_argument("--attack-start-round", type=int, default=0)
    parser.add_argument("--attack-end-round", type=int, default=50)
    args = parser.parse_args(argv)
    if not 0 <= args.attack_start_round <= args.attack_end_round:
        parser.error("A janela de ataque deve satisfazer 0 <= início <= fim.")
    if args.rounds < 2 or not 1 <= args.num_clients <= 20:
        parser.error('--rounds deve ser pelo menos 2; --num-clients deve estar entre 1 e 20.')
    selected_defenses = {defense for _, _, defense in selected_matrix(args)}
    if ('trimmed_mean' in selected_defenses and args.num_clients <= 4) or ('multikrum' in selected_defenses and args.num_clients < 2):
        parser.error('Clientes insuficientes: Trimmed Mean com trim_k=2 exige mais de 4; MultiKrum exige pelo menos 2.')
    if args.dry_run:
        matrix = selected_matrix(args)
        noun = "combinação" if len(matrix) == 1 else "combinações"
        print(f"PRÉVIA: {len(matrix)} {noun}; nenhum treino será iniciado.")
        for combination in matrix:
            print(shlex.join(build_command(*combination, args)))
        return 0
    try:
        return execute_matrix(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Erro: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
