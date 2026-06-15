def calculate_betting_payouts():
    print("--- Multi-Bet Payout Calculator ---\n")
    
    # 1. Gather all bets from the user
    try:
        num_bets = int(input("How many bets did you place? "))
    except ValueError:
        print("Please enter a valid number.")
        return

    bets = []
    total_investment = 0.0

    for i in range(num_bets):
        print(f"\n--- Bet #{i+1} ---")
        name = input("Enter a description/name for this bet: ")
        
        try:
            stake = float(input("Enter stake amount ($): "))
            odds = float(input("Enter decimal odds (e.g., 1.42): "))
        except ValueError:
            print("Invalid number entered. Restarting calculator.")
            return
            
        total_investment += stake
        bets.append({
            "name": name,
            "stake": stake,
            "odds": odds
        })

    # 2. Determine which bets won
    print("\n========================================")
    print("      SETTLE YOUR BETS (Win / Lose)      ")
    print("========================================")
    print("Type 'y' for Won or 'n' for Lost for each bet:")

    total_gross_payout = 0.0

    for bet in bets:
        result = input(f"Did [{bet['name']}] win? (y/n): ").strip().lower()
        
        if result == 'y':
            # Decimal odds payout formula: Stake * Odds
            gross_payout = bet['stake'] * bet['odds']
            total_gross_payout += gross_payout
            bet['status'] = "WON"
            bet['payout'] = gross_payout
        else:
            bet['status'] = "LOST"
            bet['payout'] = 0.0

    # 3. Calculate and display final results
    net_profit_loss = total_gross_payout - total_investment

    print("\n========================================")
    print("            FINAL BET SUMMARY           ")
    print("========================================")
    for i, bet in enumerate(bets, 1):
        print(f"Bet #{i}: {bet['name']}")
        print(f"  Stake: ${bet['stake']:.2f} | Odds: {bet['odds']:.2f} | Status: {bet['status']}")
        print(f"  Return: ${bet['payout']:.2f}\n")

    print("----------------------------------------")
    print(f"Total Money Gambled:   ${total_investment:.2f}")
    print(f"Total Cash Walkout:    ${total_gross_payout:.2f}")
    
    if net_profit_loss >= 0:
        print(f"Net Profit:            +${net_profit_loss:.2f} 💰")
    else:
        print(f"Net Loss:              -${abs(net_profit_loss):.2f} 📉")
    print("========================================")

# Execute the function
if __name__ == "__main__":
    calculate_betting_payouts()
