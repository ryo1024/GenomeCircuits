"""Report Generation Module.

Generates structured reports from SAE analysis:
- Feature interpretation reports (JSON, Markdown, HTML)
- Circuit analysis reports
- Summary dashboards
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

from genomecircuits.models.feature_stats import FeatureStats, GlobalStats
from genomecircuits.alignment.motif import FeatureMotif
from genomecircuits.alignment.multimodal import AlignmentResult
from genomecircuits.circuits.discovery import Circuit
from genomecircuits.agents.explainer import (
    FeatureExplanation,
    CircuitExplanation,
    FeatureHypothesis,
)


class ReportGenerator:
    """Generate analysis reports in multiple formats."""

    def __init__(self, output_dir: str = "./reports"):
        """Initialize report generator.

        Args:
            output_dir: Directory for output reports.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_feature_report(
        self,
        feature_stats: list[FeatureStats],
        global_stats: GlobalStats,
        explanations: Optional[list[FeatureExplanation]] = None,
        motifs: Optional[list[FeatureMotif]] = None,
        alignments: Optional[dict[str, AlignmentResult]] = None,
        format: str = "json",
        filename: Optional[str] = None,
    ) -> str:
        """Generate feature analysis report.

        Args:
            feature_stats: Statistics for each feature.
            global_stats: Global statistics.
            explanations: Optional feature explanations.
            motifs: Optional motif analysis results.
            alignments: Optional alignment results.
            format: Output format (json, markdown, html).
            filename: Output filename.

        Returns:
            Path to generated report.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = filename or f"feature_report_{timestamp}"

        if format == "json":
            return self._generate_json_report(
                feature_stats, global_stats, explanations, motifs, alignments, filename
            )
        elif format == "markdown":
            return self._generate_markdown_report(
                feature_stats, global_stats, explanations, motifs, alignments, filename
            )
        elif format == "html":
            return self._generate_html_report(
                feature_stats, global_stats, explanations, motifs, alignments, filename
            )
        else:
            raise ValueError(f"Unknown format: {format}")

    def _generate_json_report(
        self,
        feature_stats: list[FeatureStats],
        global_stats: GlobalStats,
        explanations: Optional[list[FeatureExplanation]],
        motifs: Optional[list[FeatureMotif]],
        alignments: Optional[dict[str, AlignmentResult]],
        filename: str,
    ) -> str:
        """Generate JSON format report."""
        report = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "num_features": len(feature_stats),
            },
            "global_stats": {
                "total_features": global_stats.total_features,
                "dead_features": global_stats.dead_features,
                "dead_fraction": global_stats.dead_feature_fraction,
                "mean_l0_sparsity": global_stats.mean_l0_sparsity,
                "mean_activation_frequency": global_stats.mean_activation_frequency,
            },
            "features": [],
        }

        # Build explanation and motif lookup
        exp_lookup = {}
        if explanations:
            exp_lookup = {e.feature_idx: e for e in explanations}

        motif_lookup = {}
        if motifs:
            motif_lookup = {m.feature_idx: m for m in motifs}

        for stats in feature_stats[:100]:  # Limit for file size
            feature_entry = {
                "feature_idx": stats.feature_idx,
                "statistics": {
                    "activation_frequency": stats.activation_frequency,
                    "mean_activation": stats.mean_activation,
                    "max_activation": stats.max_activation,
                    "std_activation": stats.std_activation,
                },
                "top_kmers": dict(list(stats.kmer_counts.items())[:10]),
                "example_sequences": stats.top_sequences[:5],
            }

            # Add explanation if available
            if stats.feature_idx in exp_lookup:
                exp = exp_lookup[stats.feature_idx]
                feature_entry["explanation"] = {
                    "interpretation": exp.interpretation,
                    "confidence": exp.confidence,
                    "regulatory_type": exp.regulatory_type,
                    "known_motif_match": exp.known_motif_match,
                    "functional_hypothesis": exp.functional_hypothesis,
                    "validation_experiments": exp.validation_experiments,
                }

            # Add motif if available
            if stats.feature_idx in motif_lookup:
                motif = motif_lookup[stats.feature_idx]
                if motif.motifs:
                    feature_entry["motif"] = {
                        "consensus": motif.motifs[0].consensus,
                        "information_content": motif.motifs[0].information_content,
                    }

            report["features"].append(feature_entry)

        # Add alignment results
        if alignments:
            report["alignments"] = {}
            for modality, result in alignments.items():
                report["alignments"][modality] = {
                    "mean_correlation": result.mean_correlation,
                    "max_correlation": result.max_correlation,
                    "probe_auroc": result.probe_metrics.auroc,
                    "probe_auprc": result.probe_metrics.auprc,
                    "top_features": result.top_features[:10],
                }

        # Write report
        output_path = self.output_dir / f"{filename}.json"
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        return str(output_path)

    def _generate_markdown_report(
        self,
        feature_stats: list[FeatureStats],
        global_stats: GlobalStats,
        explanations: Optional[list[FeatureExplanation]],
        motifs: Optional[list[FeatureMotif]],
        alignments: Optional[dict[str, AlignmentResult]],
        filename: str,
    ) -> str:
        """Generate Markdown format report."""
        lines = [
            "# GenomeCircuits Feature Analysis Report",
            "",
            f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
            "",
            "## Summary Statistics",
            "",
            f"- **Total Features**: {global_stats.total_features}",
            f"- **Dead Features**: {global_stats.dead_features} ({global_stats.dead_feature_fraction:.1%})",
            f"- **Mean L0 Sparsity**: {global_stats.mean_l0_sparsity:.1f}",
            f"- **Mean Activation Frequency**: {global_stats.mean_activation_frequency:.4f}",
            "",
        ]

        # Add alignment summary
        if alignments:
            lines.extend([
                "## Multi-Modal Alignment",
                "",
                "| Modality | Mean Corr | Max Corr | AUROC | AUPRC |",
                "|----------|-----------|----------|-------|-------|",
            ])
            for modality, result in alignments.items():
                lines.append(
                    f"| {modality} | {result.mean_correlation:.3f} | "
                    f"{result.max_correlation:.3f} | {result.probe_metrics.auroc:.3f} | "
                    f"{result.probe_metrics.auprc:.3f} |"
                )
            lines.append("")

        # Add top features
        exp_lookup = {e.feature_idx: e for e in explanations} if explanations else {}
        motif_lookup = {m.feature_idx: m for m in motifs} if motifs else {}

        lines.extend([
            "## Top Features",
            "",
        ])

        # Sort by activation frequency
        sorted_stats = sorted(
            feature_stats, key=lambda x: -x.activation_frequency
        )[:20]

        for stats in sorted_stats:
            lines.extend([
                f"### Feature {stats.feature_idx}",
                "",
                f"- **Activation Frequency**: {stats.activation_frequency:.4f}",
                f"- **Mean Activation**: {stats.mean_activation:.4f}",
                f"- **Max Activation**: {stats.max_activation:.4f}",
                "",
            ])

            # Add explanation
            if stats.feature_idx in exp_lookup:
                exp = exp_lookup[stats.feature_idx]
                lines.extend([
                    f"**Interpretation**: {exp.interpretation}",
                    "",
                    f"- Confidence: {exp.confidence}",
                    f"- Regulatory Type: {exp.regulatory_type}",
                    "",
                ])

                if exp.known_motif_match:
                    lines.append(f"- Matches Known Motif: {exp.known_motif_match}")

                if exp.functional_hypothesis:
                    lines.append(f"- Hypothesis: {exp.functional_hypothesis}")

                lines.append("")

            # Add motif
            if stats.feature_idx in motif_lookup:
                motif = motif_lookup[stats.feature_idx]
                if motif.motifs:
                    lines.extend([
                        f"**Consensus Motif**: `{motif.motifs[0].consensus}`",
                        f"- Information Content: {motif.motifs[0].information_content:.2f} bits",
                        "",
                    ])

            # Add top k-mers
            if stats.kmer_counts:
                lines.append("**Top K-mers**:")
                for kmer, count in list(stats.kmer_counts.items())[:5]:
                    lines.append(f"- `{kmer}`: {count}")
                lines.append("")

            lines.append("---")
            lines.append("")

        # Write report
        output_path = self.output_dir / f"{filename}.md"
        with open(output_path, "w") as f:
            f.write("\n".join(lines))

        return str(output_path)

    def _generate_html_report(
        self,
        feature_stats: list[FeatureStats],
        global_stats: GlobalStats,
        explanations: Optional[list[FeatureExplanation]],
        motifs: Optional[list[FeatureMotif]],
        alignments: Optional[dict[str, AlignmentResult]],
        filename: str,
    ) -> str:
        """Generate HTML format report."""
        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>GenomeCircuits Feature Analysis Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #2c3e50; }}
        h2 {{ color: #34495e; border-bottom: 2px solid #3498db; }}
        h3 {{ color: #7f8c8d; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; }}
        .stat-box {{ background: #ecf0f1; padding: 20px; border-radius: 8px; text-align: center; }}
        .stat-value {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
        .stat-label {{ color: #7f8c8d; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #bdc3c7; padding: 12px; text-align: left; }}
        th {{ background: #3498db; color: white; }}
        tr:nth-child(even) {{ background: #f9f9f9; }}
        .feature-card {{ background: white; border: 1px solid #bdc3c7; border-radius: 8px;
                        padding: 20px; margin: 20px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .confidence-high {{ color: #27ae60; }}
        .confidence-medium {{ color: #f39c12; }}
        .confidence-low {{ color: #e74c3c; }}
        code {{ background: #f4f4f4; padding: 2px 6px; border-radius: 4px; }}
    </style>
</head>
<body>
    <h1>GenomeCircuits Feature Analysis Report</h1>
    <p><em>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</em></p>

    <h2>Summary Statistics</h2>
    <div class="stats-grid">
        <div class="stat-box">
            <div class="stat-value">{global_stats.total_features}</div>
            <div class="stat-label">Total Features</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">{global_stats.dead_features}</div>
            <div class="stat-label">Dead Features</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">{global_stats.mean_l0_sparsity:.1f}</div>
            <div class="stat-label">Mean L0 Sparsity</div>
        </div>
        <div class="stat-box">
            <div class="stat-value">{global_stats.dead_feature_fraction:.1%}</div>
            <div class="stat-label">Dead Fraction</div>
        </div>
    </div>
"""

        # Add alignment table
        if alignments:
            html += """
    <h2>Multi-Modal Alignment</h2>
    <table>
        <tr><th>Modality</th><th>Mean Corr</th><th>Max Corr</th><th>AUROC</th><th>AUPRC</th></tr>
"""
            for modality, result in alignments.items():
                html += f"""        <tr>
            <td>{modality}</td>
            <td>{result.mean_correlation:.3f}</td>
            <td>{result.max_correlation:.3f}</td>
            <td>{result.probe_metrics.auroc:.3f}</td>
            <td>{result.probe_metrics.auprc:.3f}</td>
        </tr>
"""
            html += "    </table>"

        # Add feature cards
        exp_lookup = {e.feature_idx: e for e in explanations} if explanations else {}
        motif_lookup = {m.feature_idx: m for m in motifs} if motifs else {}

        html += "\n    <h2>Top Features</h2>\n"

        sorted_stats = sorted(feature_stats, key=lambda x: -x.activation_frequency)[:20]

        for stats in sorted_stats:
            html += f"""
    <div class="feature-card">
        <h3>Feature {stats.feature_idx}</h3>
        <p>
            <strong>Activation Frequency:</strong> {stats.activation_frequency:.4f} |
            <strong>Mean:</strong> {stats.mean_activation:.4f} |
            <strong>Max:</strong> {stats.max_activation:.4f}
        </p>
"""

            if stats.feature_idx in exp_lookup:
                exp = exp_lookup[stats.feature_idx]
                conf_class = f"confidence-{exp.confidence}"
                html += f"""
        <p><strong>Interpretation:</strong> {exp.interpretation}</p>
        <p>
            <span class="{conf_class}">Confidence: {exp.confidence}</span> |
            Regulatory Type: {exp.regulatory_type}
        </p>
"""

            if stats.feature_idx in motif_lookup:
                motif = motif_lookup[stats.feature_idx]
                if motif.motifs:
                    html += f"""
        <p><strong>Consensus:</strong> <code>{motif.motifs[0].consensus}</code>
        (IC: {motif.motifs[0].information_content:.2f} bits)</p>
"""

            # Top k-mers
            if stats.kmer_counts:
                kmers = list(stats.kmer_counts.items())[:5]
                kmer_str = ", ".join(f"<code>{k}</code>" for k, _ in kmers)
                html += f"        <p><strong>Top K-mers:</strong> {kmer_str}</p>\n"

            html += "    </div>\n"

        html += """
</body>
</html>"""

        # Write report
        output_path = self.output_dir / f"{filename}.html"
        with open(output_path, "w") as f:
            f.write(html)

        return str(output_path)

    def generate_circuit_report(
        self,
        circuits: list[Circuit],
        explanations: Optional[list[CircuitExplanation]] = None,
        format: str = "json",
        filename: Optional[str] = None,
    ) -> str:
        """Generate circuit analysis report.

        Args:
            circuits: List of discovered circuits.
            explanations: Optional circuit explanations.
            format: Output format.
            filename: Output filename.

        Returns:
            Path to generated report.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = filename or f"circuit_report_{timestamp}"

        report = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "num_circuits": len(circuits),
            },
            "circuits": [],
        }

        exp_lookup = {e.circuit_id: e for e in explanations} if explanations else {}

        for circuit in circuits[:50]:
            entry = circuit.to_dict()

            if circuit.circuit_id in exp_lookup:
                exp = exp_lookup[circuit.circuit_id]
                entry["explanation"] = {
                    "function": exp.circuit_function,
                    "pathway": exp.biological_pathway,
                    "mechanism": exp.regulatory_mechanism,
                    "confidence": exp.confidence,
                }

            report["circuits"].append(entry)

        output_path = self.output_dir / f"{filename}.json"
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        return str(output_path)


def generate_full_report(
    feature_stats: list[FeatureStats],
    global_stats: GlobalStats,
    output_dir: str = "./reports",
    explanations: Optional[list[FeatureExplanation]] = None,
    motifs: Optional[list[FeatureMotif]] = None,
    alignments: Optional[dict[str, AlignmentResult]] = None,
    circuits: Optional[list[Circuit]] = None,
    circuit_explanations: Optional[list[CircuitExplanation]] = None,
) -> dict[str, str]:
    """Generate comprehensive analysis reports in all formats.

    Args:
        feature_stats: Feature statistics.
        global_stats: Global statistics.
        output_dir: Output directory.
        explanations: Feature explanations.
        motifs: Motif analysis.
        alignments: Alignment results.
        circuits: Discovered circuits.
        circuit_explanations: Circuit explanations.

    Returns:
        Dictionary mapping format to output path.
    """
    generator = ReportGenerator(output_dir)
    outputs = {}

    # Generate feature reports in all formats
    for fmt in ["json", "markdown", "html"]:
        path = generator.generate_feature_report(
            feature_stats=feature_stats,
            global_stats=global_stats,
            explanations=explanations,
            motifs=motifs,
            alignments=alignments,
            format=fmt,
        )
        outputs[f"features_{fmt}"] = path

    # Generate circuit report
    if circuits:
        path = generator.generate_circuit_report(
            circuits=circuits,
            explanations=circuit_explanations,
        )
        outputs["circuits_json"] = path

    return outputs
