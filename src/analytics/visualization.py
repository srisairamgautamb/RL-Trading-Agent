"""Visualization utilities for trading performance."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List
from pathlib import Path


def plot_performance(
    equity_curve: np.ndarray,
    returns: Optional[np.ndarray] = None,
    trades: Optional[List[dict]] = None,
    title: str = "Trading Performance",
    save_path: Optional[str] = None,
):
    """Plot comprehensive trading performance.
    
    Args:
        equity_curve: Portfolio equity over time
        returns: Return series
        trades: List of trade dictionaries
        title: Plot title
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    ax1.plot(equity_curve, linewidth=1.5)
    ax1.set_title("Equity Curve")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Portfolio Value")
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (running_max - equity_curve) / running_max * 100
    ax2.fill_between(range(len(drawdown)), drawdown, alpha=0.7, color="red")
    ax2.set_title("Drawdown")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    if returns is not None and len(returns) > 0:
        ax3.hist(returns, bins=50, edgecolor="black", alpha=0.7)
        ax3.axvline(x=0, color="red", linestyle="--", linewidth=1.5)
        ax3.axvline(x=np.mean(returns), color="green", linestyle="--", linewidth=1.5, label=f"Mean: {np.mean(returns):.4f}")
        ax3.legend()
    ax3.set_title("Return Distribution")
    ax3.set_xlabel("Return")
    ax3.set_ylabel("Frequency")
    
    ax4 = axes[1, 1]
    if returns is not None and len(returns) > 0:
        cumulative = np.cumprod(1 + returns)
        ax4.plot(cumulative, linewidth=1.5)
    ax4.set_title("Cumulative Returns")
    ax4.set_xlabel("Time")
    ax4.set_ylabel("Cumulative Return")
    ax4.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()


def plot_drawdown(
    equity_curve: np.ndarray,
    title: str = "Drawdown Analysis",
    save_path: Optional[str] = None,
):
    """Plot detailed drawdown analysis.
    
    Args:
        equity_curve: Portfolio equity over time
        title: Plot title
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (running_max - equity_curve) / running_max
    
    ax1 = axes[0]
    ax1.plot(equity_curve, label="Equity", linewidth=1.5)
    ax1.plot(running_max, label="High Water Mark", linestyle="--", alpha=0.7)
    ax1.set_title("Equity vs High Water Mark")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Value")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.fill_between(range(len(drawdown)), drawdown * 100, alpha=0.7, color="red")
    ax2.axhline(y=np.max(drawdown) * 100, color="darkred", linestyle="--", label=f"Max DD: {np.max(drawdown):.2%}")
    ax2.set_title("Drawdown Over Time")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()


def plot_trade_analysis(
    trade_returns: np.ndarray,
    title: str = "Trade Analysis",
    save_path: Optional[str] = None,
):
    """Plot trade-level analysis.
    
    Args:
        trade_returns: Array of individual trade returns
        title: Plot title
        save_path: Path to save figure
    """
    if len(trade_returns) == 0:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    ax1 = axes[0]
    colors = ["green" if r > 0 else "red" for r in trade_returns]
    ax1.bar(range(len(trade_returns)), trade_returns, color=colors, alpha=0.7)
    ax1.axhline(y=0, color="black", linewidth=0.5)
    ax1.set_title("Trade P&L")
    ax1.set_xlabel("Trade #")
    ax1.set_ylabel("Return")
    
    ax2 = axes[1]
    cumulative = np.cumsum(trade_returns)
    ax2.plot(cumulative, linewidth=1.5)
    ax2.fill_between(range(len(cumulative)), cumulative, alpha=0.3)
    ax2.set_title("Cumulative P&L")
    ax2.set_xlabel("Trade #")
    ax2.set_ylabel("Cumulative Return")
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[2]
    wins = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns <= 0]
    
    win_rate = len(wins) / len(trade_returns) if len(trade_returns) > 0 else 0
    avg_win = np.mean(wins) if len(wins) > 0 else 0
    avg_loss = np.mean(losses) if len(losses) > 0 else 0
    
    stats_text = f"Win Rate: {win_rate:.1%}\nAvg Win: {avg_win:.4f}\nAvg Loss: {avg_loss:.4f}\nTrades: {len(trade_returns)}"
    ax3.text(0.5, 0.5, stats_text, transform=ax3.transAxes, fontsize=12, verticalalignment="center", horizontalalignment="center", bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.5))
    ax3.axis("off")
    ax3.set_title("Trade Statistics")
    
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()
